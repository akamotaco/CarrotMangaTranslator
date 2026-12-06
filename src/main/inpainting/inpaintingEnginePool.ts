import { acquireModelWorkload } from "../runtimeSupport/modelWorkload";
import type { AppPaths } from "../appPaths";
import { totalmem } from "node:os";
import type {
  FluxBackend,
  FluxMode,
  InpaintingModel,
  KoharuInpaintingBackend,
  QwenMode,
} from "../../shared/inpaintingSettingsTypes";
import type {
  InpaintingEngine,
  InpaintingRuntimeProgress,
} from "./inpaintingEngine";
import {
  acquireFluxInpaintingEngine,
  disposeCachedFluxInpaintingEngine,
} from "./fluxEnginePool";
import {
  acquireKoharuInpaintingEngine,
  disposeCachedKoharuInpaintingEngine,
} from "./koharuEnginePool";
import { normalizeComputeGpuIndex } from "../../shared/gpuSettings";
import { assertModelCleanupComplete } from "../runtimeSupport/modelCleanupBarrier";
import {
  acquireQwenInpaintingEngine,
  disposeCachedQwenInpaintingEngine,
} from "./qwenImageEngine";

export type InpaintingEngineLease = {
  engine: InpaintingEngine;
  release: () => void | Promise<void>;
};
export type InpaintingEnginePoolDependencies = {
  qwen?: {
    acquire: typeof acquireQwenInpaintingEngine;
    dispose: typeof disposeCachedQwenInpaintingEngine;
  };
  acquireFlux: (
    options: Parameters<typeof acquireFluxInpaintingEngine>[0],
  ) => Promise<InpaintingEngineLease>;
  acquireKoharu: (
    options: Parameters<typeof acquireKoharuInpaintingEngine>[0],
  ) => Promise<InpaintingEngineLease>;
  disposeFlux: (reason: string) => Promise<boolean>;
  disposeKoharu: (reason: string) => Promise<boolean>;
  totalMemoryBytes: () => number;
};
const defaultDependencies: InpaintingEnginePoolDependencies = {
  qwen: {
    acquire: acquireQwenInpaintingEngine,
    dispose: disposeCachedQwenInpaintingEngine,
  },
  acquireFlux: acquireFluxInpaintingEngine,
  acquireKoharu: acquireKoharuInpaintingEngine,
  disposeFlux: disposeCachedFluxInpaintingEngine,
  disposeKoharu: disposeCachedKoharuInpaintingEngine,
  totalMemoryBytes: totalmem,
};
export const FLUX_RECOMMENDED_UNIFIED_MEMORY_MB = 16 * 1024;
let keepResidentActive = false;
let keepResidentPreference = false;
const residentCompanionDisposers = new Set<
  (reason: string) => Promise<boolean>
>();

export function isInpaintingKeepResidentActive(): boolean {
  return keepResidentActive;
}

export function isKeepModelsResidentEnabled(): boolean {
  return keepResidentActive || keepResidentPreference;
}

export function setKeepModelsResidentPreference(enabled: boolean): void {
  keepResidentPreference = enabled;
}

export function registerResidentCompanionDisposer(
  dispose: (reason: string) => Promise<boolean>,
): void {
  residentCompanionDisposers.add(dispose);
}

export async function disposeAllResidentModels(
  reason: string,
): Promise<boolean> {
  keepResidentPreference = false;
  const settled = await Promise.allSettled([
    disposeCachedInpaintingEngines(reason),
    ...[...residentCompanionDisposers].map((dispose) => dispose(reason)),
  ]);
  const errors = settled.flatMap((result) =>
    result.status === "rejected" ? [result.reason] : [],
  );
  if (errors.length)
    throw new AggregateError(
      errors,
      "Resident model cleanup did not complete.",
    );
  return settled.some(
    (result) => result.status === "fulfilled" && result.value,
  );
}

export async function acquireInpaintingEngine(
  options: {
    appPaths: AppPaths;
    model: InpaintingModel;
    fluxBackend?: FluxBackend;
    fluxMode?: FluxMode;
    qwenMode?: QwenMode;
    koharuBackend?: KoharuInpaintingBackend;
    keepLoadedUntilExit?: boolean;
    computeGpuIndex?: number;
    allowUnsafeLowMemoryFlux?: boolean;
    signal?: AbortSignal;
    onProgress?: (progress: InpaintingRuntimeProgress) => void;
  },
  dependencies: InpaintingEnginePoolDependencies = defaultDependencies,
): Promise<InpaintingEngineLease> {
  const { signal, onProgress: _progress, ...identity } = options;
  const lease = await acquireModelWorkload(
    "inpainting",
    JSON.stringify(identity),
    signal,
    async (groupSignal) => {
      const value = await acquireNativeEngine(
        { ...options, signal: groupSignal },
        dependencies,
      );
      return {
        value: value.engine,
        release: async () => {
          await value.release();
        },
      };
    },
  );
  return { engine: lease.value, release: lease.release };
}

async function acquireNativeEngine(
  options: Parameters<typeof acquireInpaintingEngine>[0],
  dependencies: InpaintingEnginePoolDependencies,
): Promise<InpaintingEngineLease> {
  assertModelCleanupComplete();
  options.signal?.throwIfAborted();
  const computeGpuIndex = normalizeComputeGpuIndex(options.computeGpuIndex);
  const keepLoadedUntilExit = options.keepLoadedUntilExit === true;
  keepResidentActive = keepLoadedUntilExit;
  if (options.model === "qwen-image-2.1")
    return switchToQwenEngine(options, computeGpuIndex, dependencies);
  await dependencies.qwen?.dispose("switch-from-qwen");
  if (options.model === "flux-klein") {
    assertFluxMemoryPolicy({
      backend:
        options.fluxBackend ??
        (process.platform === "darwin" ? "metal-native" : "cuda-native"),
      unifiedMemoryMb: Math.floor(
        dependencies.totalMemoryBytes() / 1024 / 1024,
      ),
      allowUnsafeLowMemoryFlux: options.allowUnsafeLowMemoryFlux ?? false,
    });
    await dependencies.disposeKoharu("switch-to-flux");
    options.signal?.throwIfAborted();
    return workloadLease(
      await dependencies.acquireFlux({
        appPaths: options.appPaths,
        fluxBackend: options.fluxBackend,
        fluxMode: options.fluxMode,
        keepLoadedUntilExit,
        computeGpuIndex,
        signal: options.signal,
        onProgress: options.onProgress,
      }),
      dependencies.disposeFlux,
      keepLoadedUntilExit,
    );
  }
  await dependencies.disposeFlux("switch-to-koharu");
  options.signal?.throwIfAborted();
  return workloadLease(
    await dependencies.acquireKoharu({
      appPaths: options.appPaths,
      model: options.model,
      backend: options.koharuBackend ?? "auto",
      keepLoadedUntilExit,
      computeGpuIndex,
      signal: options.signal,
      onProgress: options.onProgress,
    }),
    dependencies.disposeKoharu,
    keepLoadedUntilExit,
  );
}

async function switchToQwenEngine(
  {
    appPaths,
    fluxBackend,
    qwenMode,
    keepLoadedUntilExit,
    signal,
    onProgress,
  }: Parameters<typeof acquireInpaintingEngine>[0],
  computeGpuIndex: ReturnType<typeof normalizeComputeGpuIndex>,
  dependencies: InpaintingEnginePoolDependencies,
) {
  const qwen = dependencies.qwen;
  if (!qwen) throw new Error("Qwen Image 2.1 실행기를 찾을 수 없습니다.");
  await Promise.all([
    dependencies.disposeFlux("switch-to-qwen"),
    dependencies.disposeKoharu("switch-to-qwen"),
  ]);
  signal?.throwIfAborted();
  const lease = await qwen.acquire({
    appPaths,
    fluxBackend,
    qwenMode,
    keepLoadedUntilExit,
    computeGpuIndex,
    signal,
    onProgress,
  });
  return workloadLease(lease, qwen.dispose, keepLoadedUntilExit === true);
}

/** The existing job owns one lease for all its sequential pages. Release means
 * actual disposal unless the user explicitly opted to keep the model loaded
 * until process exit. Never abort native cleanup. */
function workloadLease(
  lease: InpaintingEngineLease,
  dispose: (reason: string) => Promise<boolean>,
  keepLoadedUntilExit = false,
): InpaintingEngineLease {
  let releasing: Promise<void> | undefined;
  return {
    engine: lease.engine,
    release: () => {
      releasing ??= (async () => {
        await lease.release();
        if (!keepLoadedUntilExit) await dispose("workload-complete");
      })();
      return releasing;
    },
  };
}

export function assertFluxMemoryPolicy(options: {
  backend: FluxBackend;
  unifiedMemoryMb: number;
  allowUnsafeLowMemoryFlux: boolean;
}): void {
  if (
    options.backend !== "metal-native" ||
    options.unifiedMemoryMb >= FLUX_RECOMMENDED_UNIFIED_MEMORY_MB ||
    options.allowUnsafeLowMemoryFlux
  )
    return;
  throw new Error(
    `Flux Klein Metal은 통합 메모리 16GB 이상을 권장합니다. 현재 ${Math.max(0, Math.round(options.unifiedMemoryMb / 1024))}GB로 감지되었습니다. macOS 메모리 위험 경고를 확인하고 명시적으로 허용한 뒤 다시 시도하세요.`,
  );
}

export async function disposeCachedInpaintingEngines(
  reason: string,
  dependencies: InpaintingEnginePoolDependencies = defaultDependencies,
): Promise<boolean> {
  keepResidentActive = false;
  const settled = await Promise.allSettled([
    dependencies.disposeFlux(reason),
    dependencies.disposeKoharu(reason),
    ...(dependencies.qwen ? [dependencies.qwen.dispose(reason)] : []),
  ]);
  const errors = settled.flatMap((result) =>
    result.status === "rejected" ? [result.reason] : [],
  );
  if (errors.length)
    throw new AggregateError(
      errors,
      "Inpainting model cleanup did not complete.",
    );
  return settled.some(
    (result) => result.status === "fulfilled" && result.value,
  );
}
