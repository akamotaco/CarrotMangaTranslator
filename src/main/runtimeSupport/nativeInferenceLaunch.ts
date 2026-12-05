import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import {
  chmod,
  copyFile,
  lstat,
  realpath,
  symlink,
  unlink,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { normalizeComputeGpuIndex } from "../../shared/gpuSettings";
import { ensureNativeInferenceRuntime } from "./nativeInferenceRuntime";
import type { NativeInferenceBackend } from "./nativeInferencePlan";
import type { RuntimeAssetProgress } from "./modelDownloads";
import { ensureManagedKoharuRunner } from "./koharuRunner";

const execute = promisify(execFile);

type LaunchOptions = {
  runtimeDir: string;
  executable?: string;
  engine: "torch" | "diffusion" | "qwen-image";
  backend: NativeInferenceBackend;
  computeGpuIndex?: number;
  signal?: AbortSignal;
  onProgress?: (progress: RuntimeAssetProgress) => void;
};

export async function prepareNativeInferenceLaunch(
  options: LaunchOptions,
): Promise<{
  executable: string;
  manifest: string;
  env: NodeJS.ProcessEnv;
  rocmTarget?: string;
}> {
  const rocmTarget =
    options.backend === "rocm" ? await probeRocmTarget(options) : undefined;
  const runtime = await ensureNativeInferenceRuntime({
    ...options,
    rocmTarget,
  });
  let executable = options.executable ?? runtime.executable;
  if (!executable) throw new Error("Native runtime has no executable");
  if (process.platform === "darwin") {
    // Koharu's macOS bindings resolve dylibs relative to the worker executable.
    const sourceExecutable = executable;
    executable = join(runtime.directory, basename(sourceExecutable));
    if (sourceExecutable !== executable)
      await copyFile(sourceExecutable, executable);
    await chmod(executable, 0o755);
  }
  const rocmEnv =
    options.backend === "rocm"
      ? await buildRocmEnvironment(runtime.directory)
      : {};
  return {
    executable,
    manifest: runtime.manifest,
    ...(rocmTarget ? { rocmTarget } : {}),
    env: {
      PATH: [
        ...runtime.pathDirectories.map(runtimeEnvironmentPath),
        process.env.PATH,
      ]
        .filter(Boolean)
        .join(delimiter),
      ...rocmEnv,
    },
  };
}

const WINDOWS_TENSILE_MAX_DIR_LENGTH = 140;

async function buildRocmEnvironment(
  runtimeDirectory: string,
): Promise<NodeJS.ProcessEnv> {
  const coreDir = runtimeEnvironmentPath(
    join(runtimeDirectory, "_rocm_sdk_core"),
  );
  const env: NodeJS.ProcessEnv = { HIP_PATH: coreDir, ROCM_PATH: coreDir };
  if (process.platform !== "win32") return env;
  const libsBin = runtimeEnvironmentPath(
    join(runtimeDirectory, "_rocm_sdk_libraries", "bin"),
  );
  const rocblasLib = join(libsBin, "rocblas", "library");
  const hipblasltLib = join(libsBin, "hipblaslt", "library");
  const hasRocblas = existsSync(rocblasLib);
  const hasHipblaslt = existsSync(hipblasltLib);
  if (
    (!hasRocblas && !hasHipblaslt) ||
    Math.max(rocblasLib.length, hipblasltLib.length) <=
      WINDOWS_TENSILE_MAX_DIR_LENGTH
  ) {
    return env;
  }
  const shortBin = await ensureShortRocmLibrariesJunction(libsBin);
  if (hasRocblas) env.ROCBLAS_TENSILE_LIBPATH = join(shortBin, "rocblas", "library");
  if (hasHipblaslt)
    env.HIPBLASLT_TENSILE_LIBPATH = join(shortBin, "hipblaslt", "library");
  return env;
}

async function ensureShortRocmLibrariesJunction(
  targetBinDir: string,
): Promise<string> {
  const normalizedTarget = resolve(await realpath(targetBinDir));
  const digest = createHash("sha256")
    .update(normalizedTarget.toLowerCase())
    .digest("hex")
    .slice(0, 8);
  const linkPath = join(tmpdir(), `mgt-rocm-${digest}`);
  try {
    const existing = await lstat(linkPath);
    if (existing.isSymbolicLink()) {
      const current = resolve(await realpath(linkPath));
      if (current.toLowerCase() === normalizedTarget.toLowerCase()) {
        return linkPath;
      }
      await unlink(linkPath);
    }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") {
      await unlink(linkPath).catch(() => undefined);
    }
  }
  await symlink(normalizedTarget, linkPath, "junction");
  return linkPath;
}

function runtimeEnvironmentPath(path: string): string {
  // Windows SDKs may append forward slashes to these directories. Keep the
  // installer's verbatim namespace out of native-library environment paths.
  return process.platform === "win32"
    ? path
        .replace(/^\\\\\?\\UNC\\/i, "\\\\")
        .replace(/^\\\\\?\\([a-z]:\\)/i, "$1")
    : path;
}

async function probeRocmTarget(options: LaunchOptions): Promise<string> {
  const probe =
    options.engine === "qwen-image"
      ? (await ensureManagedKoharuRunner(options)).path
      : options.executable;
  if (!probe) throw new Error("ROCm probe requires an executable");
  const core = await ensureNativeInferenceRuntime({
    ...options,
    engine: "rocm-probe",
    qwenRocmProbe: options.engine === "qwen-image",
  });
  const index = normalizeComputeGpuIndex(options.computeGpuIndex) ?? 0;
  const probeEnv: NodeJS.ProcessEnv = {
    ...process.env,
    PATH: [
      ...core.pathDirectories.map(runtimeEnvironmentPath),
      process.env.PATH,
    ]
      .filter(Boolean)
      .join(delimiter),
  };
  // The probe selects a physical index; the worker applies visibility afterward.
  for (const key of [
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
  ]) {
    delete probeEnv[key];
  }
  const { stdout } = await execute(
    probe,
    ["--probe-rocm", core.manifest, String(index)],
    {
      windowsHide: true,
      timeout: 60_000,
      maxBuffer: 256 * 1024,
      signal: options.signal,
      env: probeEnv,
    },
  );
  const result = JSON.parse(stdout) as {
    schema?: unknown;
    gpu_index?: unknown;
    target?: unknown;
  };
  if (
    result.schema !== 1 ||
    result.gpu_index !== index ||
    typeof result.target !== "string" ||
    !/^gfx[0-9a-f]+$/.test(result.target)
  ) {
    throw new Error("ROCm GPU 대상 확인에 실패했습니다.");
  }
  return result.target;
}
