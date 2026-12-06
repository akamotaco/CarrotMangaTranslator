import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import {
  lstat,
  mkdir,
  readFile,
  readdir,
  rm,
  writeFile,
} from "node:fs/promises";
import {
  basename,
  join,
  relative,
  resolve,
  sep,
  toNamespacedPath,
} from "node:path";
import {
  assertRuntimeFunctions,
  loadAppRuntimeModule,
} from "../runtimeModuleLoader";
import { ensureRemoteFile, type RuntimeAssetProgress } from "./modelDownloads";
import {
  nativeInferencePlan,
  type NativeInferenceBackend,
  type NativeInferenceEngine,
} from "./nativeInferencePlan";
import {
  createRuntimeStagingDirectory,
  replaceDirectoryWithRollback,
} from "./runtimeDirectoryPublish";

type Options = {
  runtimeDir: string;
  engine: NativeInferenceEngine;
  backend: NativeInferenceBackend;
  rocmTarget?: string;
  qwenRocmProbe?: boolean;
  signal?: AbortSignal;
  onProgress?: (progress: RuntimeAssetProgress) => void;
};
type Receipt = {
  fingerprint: string;
  files: { path: string; bytes: number; sha256: string }[];
};
type Extractor = (
  archive: string,
  output: string,
  select: (name: string, path: string) => boolean,
  options: {
    abortSignal?: AbortSignal;
    limits?: { maximumEntryBytes?: number };
    preserveRelativePaths?: boolean;
  },
) => Promise<void>;
// Verified native packages (SHA-256 + exact bytes) can contain >1 GiB GPU DLLs
// such as ROCm stable-diffusion.dll; keep the 4 GiB expanded archive cap.
const VERIFIED_NATIVE_ARCHIVE_LIMITS = {
  maximumEntryBytes: 4 * 1024 * 1024 * 1024,
};
const RECEIPT_VERIFY_CONCURRENCY = 8;
const RECEIPT_CACHE_MIN_BYTES = 64 * 1024;
type VerifiedFileRecord = {
  sha256: string;
  bytes: bigint;
  mtimeNs: bigint;
  ctimeNs: bigint;
  ino: bigint;
};
const verifiedReceiptFiles = new Map<string, VerifiedFileRecord>();
const pending = new Map<string, Promise<void>>();

export async function ensureNativeInferenceRuntime(options: Options): Promise<{
  directory: string;
  manifest: string;
  pathDirectories: string[];
  executable?: string;
}> {
  options.signal?.throwIfAborted();
  const plan = nativeInferencePlan({
    ...options,
    platform: process.platform,
    arch: process.arch,
  });
  const runtimeRoot =
    process.platform === "win32" && options.backend === "rocm"
      ? toNamespacedPath(resolve(options.runtimeDir))
      : options.runtimeDir;
  const directory = resolve(runtimeRoot, plan.version);
  const fingerprint = createHash("sha256")
    .update(JSON.stringify(plan))
    .digest("hex");
  const prior = pending.get(directory);
  if (prior) {
    await waitForPriorInstall(prior, options.signal);
    return ensureNativeInferenceRuntime(options);
  }
  const installation = installRuntime(
    { ...options, runtimeDir: runtimeRoot },
    plan,
    directory,
    fingerprint,
  );
  pending.set(directory, installation);
  try {
    await installation;
  } finally {
    pending.delete(directory);
  }
  options.signal?.throwIfAborted();
  const manifest = join(directory, options.engine + "-runtime.json");
  await writeFile(
    manifest,
    JSON.stringify({
      schema: 1,
      engine: options.engine,
      backend: options.backend,
      libraries: plan.libraries.map((name) => join(directory, name)),
    }),
  );
  return {
    directory,
    manifest,
    ...(plan.executable
      ? { executable: join(directory, plan.executable) }
      : {}),
    pathDirectories: plan.pathDirectories.map((part) => join(directory, part)),
  };
}

async function waitForPriorInstall(
  prior: Promise<void>,
  signal?: AbortSignal,
): Promise<void> {
  signal?.throwIfAborted();
  await new Promise<void>((resolveWait, reject) => {
    const abort = () => reject(signal?.reason);
    signal?.addEventListener("abort", abort, { once: true });
    const finished = () => {
      signal?.removeEventListener("abort", abort);
      if (signal?.aborted) reject(signal.reason);
      else resolveWait();
    };
    // An independent waiter retries the install after the owner reports its error.
    void prior.then(finished, finished);
  });
}

async function installRuntime(
  options: Options,
  plan: ReturnType<typeof nativeInferencePlan>,
  directory: string,
  fingerprint: string,
): Promise<void> {
  const requiredFiles = [
    ...plan.libraries,
    ...(plan.executable ? [plan.executable] : []),
  ];
  if (await validReceipt(directory, fingerprint, requiredFiles)) return;
  const stage = createRuntimeStagingDirectory(directory);
  await mkdir(stage, { recursive: true });
  try {
    for (const asset of plan.packages) {
      options.signal?.throwIfAborted();
      const archive = await ensureRemoteFile({
        modelDir: join(
          options.runtimeDir,
          ".downloads",
          fingerprint.slice(0, 16),
        ),
        fileName:
          asset.id +
          "-" +
          asset.sha256.slice(0, 12) +
          (asset.format === "zip" ? ".zip" : ".tar.gz"),
        label: runtimePackageLabel(options.engine, asset.id),
        url: asset.url,
        expectedSha256: asset.sha256,
        minimumBytes: asset.bytes,
        maximumBytes: asset.bytes,
        signal: options.signal,
        onProgress: options.onProgress,
      });
      await extractRuntimePackage(archive, stage, asset, options.signal);
    }
    for (const name of requiredFiles) {
      if (!(await lstat(join(stage, name))).isFile())
        throw new Error("네이티브 런타임 파일이 없습니다: " + name);
    }
    const files = await inventory(stage);
    await writeFile(
      join(stage, ".native-runtime.json"),
      JSON.stringify({ fingerprint, files } satisfies Receipt),
    );
    options.signal?.throwIfAborted();
    await replaceDirectoryWithRollback(stage, directory);
  } catch (error) {
    await rm(stage, { recursive: true, force: true });
    throw error;
  }
}

async function extractRuntimePackage(
  archive: string,
  stage: string,
  asset: ReturnType<typeof nativeInferencePlan>["packages"][number],
  signal?: AbortSignal,
): Promise<void> {
  const functionName =
    asset.format === "zip"
      ? "extractSelectedZipEntries"
      : "extractSelectedTarEntries";
  const module = loadAppRuntimeModule(
    asset.format === "zip" ? "zipExtractor" : "tarExtractor",
  );
  assertRuntimeFunctions(module, "native inference archive", [functionName]);
  const extract = module[functionName] as Extractor;
  await extract(
    archive,
    stage,
    (name, entryPath) =>
      asset.only
        ? asset.only.includes(name)
        : asset.id.startsWith("rocm-") || asset.id.startsWith("qwen-rocm-")
          ? entryPath.startsWith("_rocm_sdk_core/") ||
            entryPath.startsWith("_rocm_sdk_libraries/")
          : /\.(dll|dylib)$/i.test(name),
    {
      abortSignal: signal,
      limits:
        asset.sha256 && asset.bytes > 0
          ? VERIFIED_NATIVE_ARCHIVE_LIMITS
          : undefined,
      preserveRelativePaths: asset.preservePaths,
    },
  );
}

function runtimePackageLabel(engine: Options["engine"], id: string) {
  return `${engine === "qwen-image" ? "Qwen Image 2.1" : "Koharu"} ${id}`;
}

async function inventory(
  root: string,
  folder = root,
): Promise<Receipt["files"]> {
  const files: Receipt["files"] = [];
  const entries = await readdir(folder, { withFileTypes: true });
  for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
    const file = join(folder, entry.name);
    if (entry.isSymbolicLink())
      throw new Error("런타임 링크는 허용하지 않습니다: " + entry.name);
    if (entry.isDirectory()) files.push(...(await inventory(root, file)));
    else {
      const metadata = await lstat(file);
      files.push({
        path: relative(root, file).split(sep).join("/"),
        bytes: metadata.size,
        sha256: await hashFile(file),
      });
    }
  }
  return files;
}

async function validReceipt(
  directory: string,
  fingerprint: string,
  libraries: string[],
): Promise<boolean> {
  try {
    const receipt = JSON.parse(
      await readFile(join(directory, ".native-runtime.json"), "utf8"),
    ) as Receipt;
    if (
      receipt.fingerprint !== fingerprint ||
      !Array.isArray(receipt.files) ||
      receipt.files.length === 0
    )
      return false;
    const paths = new Set(receipt.files.map((file) => file.path));
    if (
      paths.size !== receipt.files.length ||
      libraries.some((name) => !paths.has(name))
    )
      return false;
    return await verifyReceiptFiles(directory, receipt.files);
  } catch (_error) {
    // Missing, malformed or unreadable caches are replaced by a verified install.
    return false;
  }
}

async function verifyReceiptFiles(
  directory: string,
  files: Receipt["files"],
): Promise<boolean> {
  let cursor = 0;
  let valid = true;
  const workers = Array.from(
    { length: Math.min(RECEIPT_VERIFY_CONCURRENCY, files.length) },
    async () => {
      while (valid) {
        const index = cursor++;
        if (index >= files.length) return;
        const ok = await validReceiptFile(directory, files[index]);
        if (!ok) valid = false;
      }
    },
  );
  await Promise.all(workers);
  return valid;
}

async function hashFile(file: string): Promise<string> {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest("hex");
}

async function validReceiptFile(
  directory: string,
  file: Receipt["files"][number],
): Promise<boolean> {
  const resolved = resolve(directory, file.path);
  if (
    !resolved.startsWith(resolve(directory) + sep) ||
    basename(file.path) === ".native-runtime.json"
  )
    return false;
  const metadata = await lstat(resolved, { bigint: true });
  const expectedBytes = BigInt(file.bytes);
  if (
    !metadata.isFile() ||
    metadata.isSymbolicLink() ||
    metadata.size !== expectedBytes
  )
    return false;
  if (matchesVerifiedFileCache(resolved, file.sha256, metadata)) return true;
  if ((await hashFile(resolved)) !== file.sha256) return false;
  if (file.bytes >= RECEIPT_CACHE_MIN_BYTES) {
    verifiedReceiptFiles.set(resolved, {
      sha256: file.sha256,
      bytes: metadata.size,
      mtimeNs: metadata.mtimeNs,
      ctimeNs: metadata.ctimeNs,
      ino: metadata.ino,
    });
  }
  return true;
}

function matchesVerifiedFileCache(
  resolved: string,
  sha256: string,
  metadata: { size: bigint; mtimeNs: bigint; ctimeNs: bigint; ino: bigint },
): boolean {
  const cached = verifiedReceiptFiles.get(resolved);
  return Boolean(
    cached &&
      cached.sha256 === sha256 &&
      cached.bytes === metadata.size &&
      cached.mtimeNs === metadata.mtimeNs &&
      cached.ctimeNs === metadata.ctimeNs &&
      cached.ino === metadata.ino,
  );
}
