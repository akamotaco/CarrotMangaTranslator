import { randomBytes, timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import type { TranslationOptions } from "../appSettings";
import { loadAppRuntimeModule } from "../runtimeModuleLoader";
import {
  JsonLinesWorkerClient,
  type JsonLinesWorkerResponse,
} from "../runtimeSupport/jsonLinesWorkerClient";
import { LeasedIdleResourcePool } from "../runtimeSupport/leasedIdleResource";
import { releaseModelResource } from "../runtimeSupport/modelCleanupBarrier";
import { logPipelineInfo, logPipelineWarning } from "./pipelineLogger";

const HAYAI_GPU_WORKER_IDLE_TTL_MS = 5 * 60 * 1000;

export type HayaiWorkerRequest = {
  image: string;
  regions: string;
  output: string;
  maxNewTokens?: number;
};

export type HayaiWorkerResponse = JsonLinesWorkerResponse & {
  fatal?: boolean;
  count?: number;
};

export type HayaiWorkerClient = JsonLinesWorkerClient<
  HayaiWorkerRequest,
  HayaiWorkerResponse
>;

type PooledHayaiEntry = {
  worker: HayaiWorkerClient;
  healthy: boolean;
  onOutput?: (line: string) => void;
};

type RuntimeLayout = { pythonPath?: string; runtimeDir?: string };

const gpuWorkerPool = new LeasedIdleResourcePool<PooledHayaiEntry>({
  idleTtlMs: HAYAI_GPU_WORKER_IDLE_TTL_MS,
  isReusable: (entry) => entry.healthy,
  dispose: (entry) => releaseModelResource(entry.worker, () => entry.worker.dispose()),
});

export function createHayaiWorkerClient(options: {
  executable: string;
  args: string[];
  env: NodeJS.ProcessEnv;
  ocrDevice: TranslationOptions["ocrDevice"];
  requestTimeoutMs: number;
  onStderrLine: (line: string) => void;
  onSpawnCpu?: (pid: number | null) => void;
}): HayaiWorkerClient {
  return new JsonLinesWorkerClient<HayaiWorkerRequest, HayaiWorkerResponse>({
    executable: options.executable,
    args: options.args,
    env: options.env,
    workerName: "HayaiOCR",
    requestTimeoutMs: options.requestTimeoutMs,
    buildExitError: (code, stderr) =>
      Object.assign(new Error(`HayaiOCR 종료 (${code}): ${stderr}`), {
        nonRetriable: options.ocrDevice === "gpu",
      }),
    buildNotRunningError: (stderr) =>
      Object.assign(new Error(`HayaiOCR 실행 불가: ${stderr}`), {
        nonRetriable: options.ocrDevice === "gpu",
      }),
    sanitizeStderr: (text) => text,
    onStderr: (text) => {
      text.split(/[\r\n]+/).forEach(options.onStderrLine);
      logPipelineInfo("HayaiOCR", { detail: text.slice(-1600) });
    },
    onSpawn: (pid) => {
      if (options.ocrDevice === "cpu") options.onSpawnCpu?.(pid);
    },
    onTerminationError: (error) =>
      logPipelineWarning("HayaiOCR cleanup failed", { error }),
  });
}

let isResidentPolicy: () => boolean = () => false;

export function configureHayaiWorkerResidency(policy: () => boolean): void {
  isResidentPolicy = policy;
}

export function shouldKeepHayaiWorkerResident(): boolean {
  return isResidentPolicy();
}

export async function acquirePooledHayaiGpuWorker(options: {
  executable: string;
  args: string[];
  env: NodeJS.ProcessEnv;
  requestTimeoutMs: number;
  keepResident?: boolean;
  onOutput?: (line: string) => void;
}) {
  const key = buildPoolKey(options.executable, options.args, options.env);
  const lease = await gpuWorkerPool.acquire(
    key,
    async () => {
      const callbacks: { onOutput?: (line: string) => void } = {};
      const worker = createHayaiWorkerClient({
        executable: options.executable,
        args: options.args,
        env: options.env,
        ocrDevice: "gpu",
        requestTimeoutMs: options.requestTimeoutMs,
        onStderrLine: (line) => callbacks.onOutput?.(line),
      });
      return {
        worker,
        healthy: true,
        get onOutput() {
          return callbacks.onOutput;
        },
        set onOutput(next: ((line: string) => void) | undefined) {
          callbacks.onOutput = next;
        },
      };
    },
    { keepResident: options.keepResident === true },
  );
  lease.resource.onOutput = options.onOutput;
  let released = false;
  return {
    worker: lease.resource.worker,
    reused: lease.reused,
    markUnhealthy: async () => {
      lease.resource.healthy = false;
      if (!released) {
        released = true;
        lease.resource.onOutput = undefined;
        lease.release();
      }
      await gpuWorkerPool.dispose("hayai-worker-unhealthy");
    },
    release: () => {
      if (released) return;
      released = true;
      lease.resource.onOutput = undefined;
      lease.release();
    },
  };
}

export function disposeCachedHayaiWorkers(reason: string): Promise<boolean> {
  return gpuWorkerPool.dispose(reason);
}

export async function openHayaiGpuBridge(
  options: TranslationOptions,
  signal?: AbortSignal,
): Promise<{ url: string; token: string; close: () => Promise<void> } | null> {
  if (options.ocrDevice !== "gpu") return null;
  const prepared = await prepareManagedGpuWorkerSpec(options);
  if (!prepared) return null;
  const leased = await acquirePooledHayaiGpuWorker({
    ...prepared,
    keepResident: shouldKeepHayaiWorkerResident(),
  });
  const token = randomBytes(24).toString("hex");
  const server = createServer((req, res) => {
    void handleBridgeRequest(req, res, token, leased, signal);
  });
  try {
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => resolve());
    });
  } catch (error) {
    leased.release();
    throw error;
  }
  const port = (server.address() as AddressInfo).port;
  return {
    url: `http://127.0.0.1:${port}/recognize`,
    token,
    close: async () => {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      leased.release();
    },
  };
}

async function prepareManagedGpuWorkerSpec(options: TranslationOptions) {
  const simplePage = loadAppRuntimeModule("simplePage") as {
    ensureOcrRuntime: (opts: TranslationOptions) => Promise<RuntimeLayout>;
  };
  const runtime = await simplePage.ensureOcrRuntime(options);
  options.abortSignal?.throwIfAborted();
  const commands = loadAppRuntimeModule("ocrCommands") as {
    buildOcrBboxCommand: (
      opts: TranslationOptions,
      provider: string,
      output: string,
      rt: RuntimeLayout,
    ) => { executable: string; args: string[] };
  };
  const command = commands.buildOcrBboxCommand(
    {
      ...options,
      imagePath: options.imagePath || "bridge.png",
      ocrBboxRegionsPath: options.ocrBboxRegionsPath || "bridge-regions.json",
    },
    "hayai-regions",
    join(options.workingDir || ".", "bridge-output.json"),
    runtime,
  );
  if (!command.args.some((arg) => /[/\\]hayai-bboxes\.py$/.test(arg)))
    return null;
  const environment = loadAppRuntimeModule("ocrEnvironment") as {
    buildOcrRuntimeEnv: (
      opts: TranslationOptions,
      rt: RuntimeLayout,
    ) => NodeJS.ProcessEnv;
  };
  const progress = loadAppRuntimeModule("ocrProgress") as {
    resolveOcrBboxTimeoutMs: (pages: number) => number;
  };
  return {
    executable: command.executable,
    args: normalizeWorkerArgs(command.args),
    env: environment.buildOcrRuntimeEnv(options, runtime),
    requestTimeoutMs: progress.resolveOcrBboxTimeoutMs(1),
  };
}

function normalizeWorkerArgs(args: string[]): string[] {
  const cleaned: string[] = [];
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--image" || args[i] === "--regions" || args[i] === "--output") {
      i += 1;
      continue;
    }
    cleaned.push(args[i]);
  }
  if (!cleaned.includes("--worker")) cleaned.push("--worker");
  return cleaned;
}

function buildPoolKey(
  executable: string,
  args: string[],
  env: NodeJS.ProcessEnv,
): string {
  return JSON.stringify([
    executable,
    normalizeWorkerArgs(args),
    env.MANGA_TRANSLATOR_OCR_GPU_BACKEND ?? "",
    env.HIP_VISIBLE_DEVICES ?? "",
    env.CUDA_VISIBLE_DEVICES ?? "",
    env.MGT_HAYAI_XPU_INDEX ?? "",
  ]);
}

async function handleBridgeRequest(
  req: IncomingMessage,
  res: ServerResponse,
  expectedToken: string,
  leased: Awaited<ReturnType<typeof acquirePooledHayaiGpuWorker>>,
  signal?: AbortSignal,
) {
  if (req.method !== "POST" || req.url !== "/recognize" || !validToken(req, expectedToken)) {
    res.writeHead(403).end(JSON.stringify({ ok: false, error: "forbidden" }));
    return;
  }
  try {
    const body = JSON.parse(await readBody(req)) as HayaiWorkerRequest;
    const { response } = leased.worker.startRequest(body, signal);
    const result = await response;
    if (!result.ok) {
      if (result.fatal) await leased.markUnhealthy();
      res.writeHead(500).end(JSON.stringify({ ok: false, error: result.error }));
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" }).end(
      JSON.stringify({
        ok: true,
        output: body.output,
        count: result.count ?? 0,
      }),
    );
  } catch (error) {
    await leased.markUnhealthy();
    res.writeHead(500).end(
      JSON.stringify({
        ok: false,
        error: error instanceof Error ? error.message : String(error),
      }),
    );
  }
}

function validToken(req: IncomingMessage, expected: string): boolean {
  const actual = String(req.headers["x-mgt-hayai-token"] ?? "");
  const a = Buffer.from(actual);
  const b = Buffer.from(expected);
  return a.length === b.length && timingSafeEqual(a, b);
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}
