import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveKoharuRocmRuntime } from "../src/main/bubbleLayout/rocmRuntime";
import {
  disposeRocmLayout,
  tryRocmLayout,
} from "../src/main/bubbleLayout/rocmDetector";
import { cacheNativeLayoutResults } from "../src/main/bubbleLayout/nativeResultCache";
import { layoutDeviceRequest } from "../src/main/runtimeSupport/directMlAdapterPolicy";

const { probe, ensure, detectGpu } = vi.hoisted(() => ({
  probe: vi.fn(),
  ensure: vi.fn(),
  detectGpu: vi.fn(),
}));

vi.mock("electron", () => ({ app: { isPackaged: false } }));
vi.mock("node:child_process", async (original) => ({
  ...(await original<typeof import("node:child_process")>()),
  execFile: Object.assign(vi.fn(), {
    [Symbol.for("nodejs.util.promisify.custom")]: probe,
  }),
}));

const tempDirs: string[] = [];

afterEach(async () => {
  vi.resetAllMocks();
  await disposeRocmLayout();
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) await rm(dir, { recursive: true, force: true });
  }
});

async function makeTempRuntimeFixture() {
  const root = await mkdtemp(join(tmpdir(), "koharu-rocm-test-"));
  tempDirs.push(root);
  const scriptPath = join(root, "koharu-layout-rocm.py");
  const pythonPath = join(root, "python.exe");
  await writeFile(scriptPath, "# stub", "utf8");
  await writeFile(pythonPath, "", "utf8");
  return {
    root,
    pythonPath,
    paths: {
      runtimeDir: root,
      toolsDir: root,
      ocrRuntimeDir: root,
    },
  };
}

describe("KoharuLayout ROCm runtime & detector", () => {
  it("resolves and probes the managed HayaiOCR ROCm runtime on gfx1151", async () => {
    const { root, pythonPath, paths } = await makeTempRuntimeFixture();
    const signal = new AbortController().signal;
    detectGpu.mockResolvedValue({
      name: "AMD Radeon(TM) 8060S Graphics",
      memoryMb: 98304,
      rtxGeneration: null,
      computeCapability: null,
      vendor: "amd",
      rocmArch: null,
      rocmTarget: "gfx1151",
      supportsRocm: true,
      supportsVulkan: true,
    });
    ensure.mockResolvedValue({
      pythonPath,
      packageDir: "pkg",
      usesTargetPackageDir: false,
    });
    probe.mockResolvedValue({ stdout: "AMD Radeon(TM) 8060S Graphics\n" });

    const device = layoutDeviceRequest(
      { computeGpuIndex: 0 },
      { device: "gpu", gpuBackend: "rocm-transformers" },
    );
    const launch = await resolveKoharuRocmRuntime(root, device, signal, paths, {
      detectGpu,
      ensureOcrRuntime: ensure,
    });

    expect(ensure).toHaveBeenCalledWith(
      expect.objectContaining({
        ocrPipeline: "hayai",
        ocrDevice: "gpu",
        ocrGpuBackend: "rocm-transformers",
        computeGpuIndex: 0,
        abortSignal: signal,
      }),
    );
    expect(probe).toHaveBeenCalledWith(
      pythonPath,
      expect.arrayContaining(["--probe", ""]),
      expect.objectContaining({ signal }),
    );
    expect(launch).toMatchObject({
      executable: pythonPath,
      deviceName: "AMD Radeon(TM) 8060S Graphics",
      packageDir: undefined,
    });
  });

  it("returns undefined for NVIDIA GPUs or explicit CUDA backend", async () => {
    const { root, paths } = await makeTempRuntimeFixture();
    const signal = new AbortController().signal;
    detectGpu.mockResolvedValue({
      name: "NVIDIA GeForce RTX 4090",
      memoryMb: 24576,
      rtxGeneration: 40,
      computeCapability: 8.9,
      vendor: "nvidia",
      rocmArch: null,
      rocmTarget: null,
      supportsRocm: false,
      supportsVulkan: true,
    });

    await expect(
      resolveKoharuRocmRuntime(
        root,
        { computeGpuBackend: "rocm-transformers" },
        signal,
        paths,
        { detectGpu, ensureOcrRuntime: ensure },
      ),
    ).resolves.toBeUndefined();

    await expect(
      resolveKoharuRocmRuntime(
        root,
        { computeGpuBackend: "cuda" },
        signal,
        paths,
        { detectGpu, ensureOcrRuntime: ensure },
      ),
    ).resolves.toBeUndefined();
    expect(ensure).not.toHaveBeenCalled();
  });

  it("skips tryRocmLayout when providerPreference is set or backend is cuda", () => {
    const baseRequest = {
      bitmap: new Uint8Array(16),
      width: 2,
      height: 2,
      modelPath: "C:\\models\\koharu-layout-rfdetr-highres-1920\\model.onnx",
    };
    expect(
      tryRocmLayout({ ...baseRequest, providerPreference: ["cpu"] }),
    ).toBeUndefined();
    expect(
      tryRocmLayout({
        ...baseRequest,
        directMl: { computeGpuBackend: "cuda" },
      }),
    ).toBeUndefined();
  });

  it("caches executionProvider: 'rocm' detections in nativeResultCache", async () => {
    const { root } = await makeTempRuntimeFixture();
    const modelPath = join(root, "model.onnx");
    await writeFile(modelPath, "onnx-stub", "utf8");
    const infer = vi.fn().mockResolvedValue({
      imageWidth: 2,
      imageHeight: 2,
      executionProvider: "rocm" as const,
      detections: [],
    });
    const cached = cacheNativeLayoutResults(infer);
    const req = {
      bitmap: new Uint8Array(16),
      width: 2,
      height: 2,
      modelPath,
      directMl: { computeGpuBackend: "rocm-transformers" as const },
    };

    const first = await cached(req);
    const second = await cached(req);
    expect(first.executionProvider).toBe("rocm");
    expect(second.executionProvider).toBe("rocm");
    expect(infer).toHaveBeenCalledTimes(1);
  });
});
