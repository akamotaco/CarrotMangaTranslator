import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { promisify } from "node:util";
import type { AppPaths } from "../appPaths";
import { detectBestGpuInfo } from "../gpuInfo";
import { supportsWindowsRocmOcrGpu } from "../settings/ocrRocmSupport";
import {
  loadSimplePageRuntime,
  type SimplePageRuntime,
} from "../simplePageRuntime";
import type { DirectMlDeviceRequest } from "../runtimeSupport/directMlAdapterPolicy";

const execute = promisify(execFile);

export type KoharuRocmRuntimeLaunch = {
  executable: string;
  packageDir?: string;
  script: string;
  deviceName: string;
  env: NodeJS.ProcessEnv;
};

function isRocmBackendRequested(selected: DirectMlDeviceRequest["computeGpuBackend"]) {
  return !selected || selected === "rocm-transformers" || selected === "auto";
}

function buildRocmProbeEnv(computeGpuIndex?: number): NodeJS.ProcessEnv {
  return {
    ...process.env,
    PYTHONNOUSERSITE: "1",
    ...(computeGpuIndex !== undefined
      ? { HIP_VISIBLE_DEVICES: String(computeGpuIndex) }
      : {}),
  };
}

async function probeRocmPython(options: {
  executable: string;
  script: string;
  packageDir?: string;
  fallbackName?: string | null;
  computeGpuIndex?: number;
  signal: AbortSignal;
}): Promise<KoharuRocmRuntimeLaunch> {
  const env = buildRocmProbeEnv(options.computeGpuIndex);
  const { stdout } = await execute(
    options.executable,
    ["-I", "-B", "-X", "utf8", options.script, "--probe", options.packageDir ?? ""],
    { env, signal: options.signal, timeout: 30_000, windowsHide: true },
  );
  return {
    executable: options.executable,
    packageDir: options.packageDir,
    script: options.script,
    deviceName: stdout.trim() || options.fallbackName || "AMD ROCm GPU",
    env,
  };
}

export async function resolveKoharuRocmRuntime(
  root: string,
  device: DirectMlDeviceRequest = {},
  signal: AbortSignal,
  paths: Pick<AppPaths, "runtimeDir" | "toolsDir" | "ocrRuntimeDir">,
  ports: {
    detectGpu?: typeof detectBestGpuInfo;
    ensureOcrRuntime?: SimplePageRuntime["ensureOcrRuntime"];
  } = {},
): Promise<KoharuRocmRuntimeLaunch | undefined> {
  if (!isRocmBackendRequested(device.computeGpuBackend)) return undefined;
  const gpu = await (ports.detectGpu ?? detectBestGpuInfo)();
  if (!supportsWindowsRocmOcrGpu(gpu, "hayai")) return undefined;
  const script = join(paths.runtimeDir, "koharu-layout-rocm.py");
  if (!existsSync(script)) return undefined;
  const ensure =
    ports.ensureOcrRuntime ??
    loadSimplePageRuntime(paths.runtimeDir).ensureOcrRuntime;
  const runtime = await ensure({
    workingDir: root,
    toolsDir: paths.toolsDir,
    ocrRuntimeDir: paths.ocrRuntimeDir,
    ocrPipeline: "hayai",
    ocrDevice: "gpu",
    ocrGpuBackend: "rocm-transformers",
    computeGpuIndex: device.computeGpuIndex,
    abortSignal: signal,
  });
  signal.throwIfAborted();
  if (!runtime.pythonPath || !existsSync(runtime.pythonPath)) return undefined;
  return probeRocmPython({
    executable: runtime.pythonPath,
    script,
    packageDir: runtime.usesTargetPackageDir ? runtime.packageDir : undefined,
    fallbackName: gpu?.name,
    computeGpuIndex: device.computeGpuIndex,
    signal,
  });
}
