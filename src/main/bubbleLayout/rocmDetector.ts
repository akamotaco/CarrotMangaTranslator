import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { getAppPaths } from "../appPaths";
import { getLogPath, logInfo, logWarn } from "../logger";
import { InferenceUtilityProcess } from "../runtimeSupport/inferenceUtilityProcess";
import { JsonLinesWorkerClient } from "../runtimeSupport/jsonLinesWorkerClient";
import type {
  ComicPageDetectionResult,
  NativeLayoutRequest,
} from "./contracts";
import type { SparseLayoutTransfer } from "./sparseLayoutWorker";
import {
  resolveKoharuRocmRuntime,
  type KoharuRocmRuntimeLaunch,
} from "./rocmRuntime";

const transfer = new InferenceUtilityProcess<
  SparseLayoutTransfer,
  ComicPageDetectionResult | null
>(join(__dirname, "sparseLayoutWorker.js"), "KoharuLayout ROCm raster", () =>
  getLogPath(),
);

type ActiveRocmSession = {
  worker: JsonLinesWorkerClient<{ config: string }>;
  key: string;
  launch: KoharuRocmRuntimeLaunch;
  ready: boolean;
};

const failed = new Set<string>();
let active: ActiveRocmSession | undefined;
let tail: Promise<unknown> = Promise.resolve();

function enqueue<T>(task: () => Promise<T>): Promise<T> {
  const next = tail.then(task);
  tail = Promise.allSettled([next]);
  return next;
}

async function createSession(
  request: NativeLayoutRequest,
  key: string,
  signal: AbortSignal,
): Promise<ActiveRocmSession | undefined> {
  const root = dirname(dirname(dirname(dirname(request.modelPath))));
  const paths = getAppPaths();
  const launch = await resolveKoharuRocmRuntime(
    root,
    request.directMl,
    signal,
    paths,
  );
  if (!launch) return undefined;
  const worker = new JsonLinesWorkerClient<{ config: string }>({
    executable: launch.executable,
    args: ["-I", "-B", "-X", "utf8", launch.script],
    env: launch.env,
    workerName: "KoharuLayout ROCm",
    shutdownTimeoutMs: 10_000,
    buildExitError: (code, stderr) =>
      new Error(`KoharuLayout ROCm (${code}): ${stderr}`),
    buildNotRunningError: (stderr) =>
      new Error(`KoharuLayout ROCm: ${stderr}`),
    sanitizeStderr: (text) => text,
    onStderr: () => {},
    onTerminationError: (error) =>
      logWarn("KoharuLayout ROCm worker termination error", { error }),
  });
  return { worker, key, launch, ready: false };
}

async function infer(
  request: NativeLayoutRequest,
  session: ActiveRocmSession,
  signal: AbortSignal,
): Promise<ComicPageDetectionResult | undefined> {
  const dir = await mkdtemp(join(tmpdir(), "koharu-rocm-"));
  try {
    const input = join(dir, "input.f32");
    const output = join(dir, "output.bin");
    const config = join(dir, "request.json");
    const { width, height } = request;
    await transfer.run(
      { phase: "prepare", width, height, bitmap: request.bitmap, path: input },
      signal,
    );
    await writeFile(
      config,
      JSON.stringify({
        input,
        output,
        model: request.modelPath,
        packageDir: session.launch.packageDir,
      }),
    );
    const { response } = session.worker.startRequest({ config }, signal);
    const result = await response;
    if (!result.ok) {
      throw new Error(result.error || "KoharuLayout ROCm inference failed");
    }
    if (!session.ready) {
      session.ready = true;
      logInfo("KoharuLayout execution provider ready", {
        provider: "rocm",
        adapter: { name: session.launch.deviceName },
        requested: request.directMl,
      });
    }
    return (
      (await transfer.run(
        {
          phase: "decode",
          width,
          height,
          path: output,
          executionProvider: "rocm",
        },
        signal,
      )) ?? undefined
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

export function tryRocmLayout(
  request: NativeLayoutRequest,
  signal?: AbortSignal,
): Promise<ComicPageDetectionResult | undefined> | undefined {
  if (
    process.platform !== "win32" ||
    process.arch !== "x64" ||
    request.providerPreference ||
    basename(dirname(request.modelPath)) !== "koharu-layout-rfdetr-highres-1920"
  ) {
    return undefined;
  }
  const selected = request.directMl?.computeGpuBackend;
  if (selected && selected !== "rocm-transformers" && selected !== "auto") {
    return undefined;
  }
  const key = JSON.stringify([
    request.modelPath,
    selected,
    request.directMl?.computeGpuIndex,
  ]);
  return enqueue(async () => {
    const running = signal ?? new AbortController().signal;
    running.throwIfAborted();
    if (failed.has(key)) return undefined;
    try {
      if (active?.key !== key || !active.worker.isHealthy()) {
        await active?.worker.dispose();
        active = await createSession(request, key, running);
      }
      if (active) return await infer(request, active, running);
    } catch (error) {
      await active?.worker.dispose();
      active = undefined;
      running.throwIfAborted();
      failed.add(key);
      logWarn("KoharuLayout ROCm unavailable; using the original CPU graph", {
        error,
      });
    }
    return undefined;
  });
}

export function disposeRocmLayout(): Promise<boolean> {
  return enqueue(async () => {
    const session = active;
    active = undefined;
    failed.clear();
    await session?.worker.dispose();
    const released = await transfer.dispose();
    return Boolean(session) || released;
  });
}
