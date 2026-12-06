import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { TranslationOptions } from "../appSettings";
import { loadAppRuntimeModule } from "../runtimeModuleLoader";
import {
  acquirePooledHayaiGpuWorker,
  createHayaiWorkerClient,
  shouldKeepHayaiWorkerResident,
  type HayaiWorkerClient,
  type HayaiWorkerResponse,
} from "./hayaiWorkerPool";
import type { OcrBboxResult } from "./types";

type RuntimeLayout = { pythonPath?: string; runtimeDir?: string };
type OcrCommands = {
  buildOcrBboxCommand: (
    options: TranslationOptions,
    provider: string,
    output: string,
    runtime: RuntimeLayout,
  ) => { executable: string; args: string[] };
};

type WorkerHandle = {
  worker: HayaiWorkerClient;
  dispose: () => Promise<void>;
  markUnhealthy: () => Promise<void>;
};

export async function startHayaiRecognitionSession(
  options: TranslationOptions,
  normalize: (options: TranslationOptions) => Promise<OcrBboxResult>,
) {
  if (
    options.skipOcrBboxHints ||
    options.ocrBboxHints !== undefined ||
    options.ocrBboxResult !== undefined ||
    options.ocrBboxHintsPath
  )
    return { collect: normalize, dispose: () => Promise.resolve() };
  const simplePage = loadAppRuntimeModule("simplePage") as {
    ensureOcrRuntime: (options: TranslationOptions) => Promise<RuntimeLayout>;
  };
  const runtime = await simplePage.ensureOcrRuntime(options);
  options.abortSignal?.throwIfAborted();
  const commands = loadAppRuntimeModule("ocrCommands") as OcrCommands;
  const command = commands.buildOcrBboxCommand(
    options,
    "hayai-regions",
    join(options.outputDir, "ocr-bbox-hints.json"),
    runtime,
  );
  const environment = loadAppRuntimeModule("ocrEnvironment") as {
    buildOcrRuntimeEnv: (
      options: TranslationOptions,
      runtime: RuntimeLayout,
    ) => NodeJS.ProcessEnv;
  };
  // Custom OCR commands own their protocol and cannot become JSON workers.
  if (!command.args.some((arg) => /[/\\]hayai-bboxes\.py$/.test(arg)))
    return { collect: normalize, dispose: () => Promise.resolve() };
  const handle = await acquireHayaiWorker(
    options,
    command,
    environment.buildOcrRuntimeEnv(options, runtime),
  );
  return {
    dispose: () => handle.dispose(),
    collect: (page: TranslationOptions) =>
      readHayaiWorkerPage(handle, page, normalize),
  };
}

async function acquireHayaiWorker(
  options: TranslationOptions,
  command: { executable: string; args: string[] },
  env: NodeJS.ProcessEnv,
): Promise<WorkerHandle> {
  const progress = loadAppRuntimeModule("ocrProgress") as {
    resolveOcrBboxTimeoutMs: (pages: number) => number;
  };
  const progressHandlers = loadAppRuntimeModule("ocrProgressHandlers") as {
    createOcrCommandProgressHandler: (
      options: TranslationOptions,
      config: { engineLabel: string },
    ) => (line: string) => void;
  };
  const onOutput = progressHandlers.createOcrCommandProgressHandler(options, {
    engineLabel: "HayaiOCR",
  });
  const requestTimeoutMs = progress.resolveOcrBboxTimeoutMs(1);
  const args = [...command.args, "--worker"];
  if (options.ocrDevice === "gpu") {
    const leased = await acquirePooledHayaiGpuWorker({
      executable: command.executable,
      args,
      env,
      requestTimeoutMs,
      keepResident: shouldKeepHayaiWorkerResident(),
      onOutput,
    });
    return {
      worker: leased.worker,
      dispose: async () => leased.release(),
      markUnhealthy: () => leased.markUnhealthy(),
    };
  }
  const shell = loadAppRuntimeModule("shellCommand") as {
    lowerProcessPriority: (
      pid: number | null,
      onOutput: (line: string) => void,
    ) => void;
  };
  const worker = createHayaiWorkerClient({
    executable: command.executable,
    args,
    env,
    ocrDevice: options.ocrDevice,
    requestTimeoutMs,
    onStderrLine: onOutput,
    onSpawnCpu: (pid) => shell.lowerProcessPriority(pid, onOutput),
  });
  return {
    worker,
    dispose: () => worker.dispose(),
    markUnhealthy: () => worker.dispose(),
  };
}

async function readHayaiWorkerPage(
  handle: WorkerHandle,
  page: TranslationOptions,
  normalize: (options: TranslationOptions) => Promise<OcrBboxResult>,
) {
  page.abortSignal?.throwIfAborted();
  if (!page.ocrBboxRegionsPath)
    throw new Error("HayaiOCR 고정 영역 입력이 필요합니다.");
  const output = join(page.outputDir, "ocr-bbox-hints.json");
  let result: HayaiWorkerResponse;
  try {
    const { response } = handle.worker.startRequest(
      { image: page.imagePath, regions: page.ocrBboxRegionsPath, output },
      page.abortSignal,
    );
    result = await response;
  } catch (error) {
    await handle.markUnhealthy();
    if (page.ocrDevice === "gpu" && !page.abortSignal?.aborted)
      throw Object.assign(
        new Error("HayaiOCR GPU 실행 실패 — 작업을 중지합니다", {
          cause: error,
        }),
        { nonRetriable: true },
      );
    throw error;
  }
  if (!result.ok) {
    if (result.fatal) await handle.markUnhealthy();
    throw Object.assign(new Error(result.error ?? "HayaiOCR 판독 실패"), {
      nonRetriable: result.fatal,
    });
  }
  page.abortSignal?.throwIfAborted();
  const payload: unknown = JSON.parse(await readFile(output, "utf8"));
  const recognized = await normalize({ ...page, ocrBboxHints: payload });
  return {
    ...recognized,
    diagnostics: [
      {
        provider: "hayai-regions",
        outputPath: output,
        reusedRuntime: true,
      },
    ],
  };
}
