import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resolveDefaultAppSettings } from "../src/main/appSettings";
import {
  makeChapter,
  makeContext,
  makePage,
  makeRuntime,
} from "./inpaintingBubbleLayoutJob.fixture";

const mocks = vi.hoisted(() => ({
  detectKoharuPageLayout: vi.fn(),
  ensureKoharuLayoutAssets: vi.fn(),
  disposeCachedKoharuLayoutSessions: vi.fn(async () => true),
}));

vi.mock("electron", async () => ({
  nativeImage: (await import("./mcpImageNative.fixture")).imageNativeBoundary,
}));

vi.mock("../src/main/bubbleLayout/assets", () => ({
  ensureKoharuLayoutAssets: mocks.ensureKoharuLayoutAssets,
}));

vi.mock("../src/main/bubbleLayout/detector", () => ({
  detectKoharuPageLayout: mocks.detectKoharuPageLayout,
}));

vi.mock("../src/main/bubbleLayout/session", () => ({
  disposeCachedKoharuLayoutSessions: mocks.disposeCachedKoharuLayoutSessions,
}));

const tempDirs: string[] = [];

beforeEach(() => {
  vi.clearAllMocks();
  mocks.ensureKoharuLayoutAssets.mockResolvedValue({
    modelPath: "model.onnx",
  });
  mocks.detectKoharuPageLayout.mockResolvedValue({
    imageWidth: 100,
    imageHeight: 100,
    executionProvider: "rocm",
    detections: [],
  });
});

afterEach(async () => {
  await Promise.all(
    tempDirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })),
  );
});

describe("keepLoadedUntilExit residency across KoharuLayout and inpainting jobs", () => {
  it("keeps KoharuLayout sessions alive during preparePages when keepLoadedUntilExit is true", async () => {
    const root = await mkdtemp(join(tmpdir(), "keep-resident-facade-"));
    tempDirs.push(root);
    const original = join(root, "page.png");
    await writeFile(original, "png-bytes", "utf8");
    const page = { ...makePage(), imagePath: original };
    const { createProductionBubbleLayoutRunner } =
      await import("../src/main/bubbleLayout/bubbleLayoutFacade");

    const residentRunner = createProductionBubbleLayoutRunner({
      dataRoot: root,
      keepLoadedUntilExit: true,
    });
    await residentRunner.preparePages?.([page], new AbortController().signal);
    expect(mocks.disposeCachedKoharuLayoutSessions).not.toHaveBeenCalled();
    await residentRunner.dispose?.();

    const defaultRunner = createProductionBubbleLayoutRunner({
      dataRoot: root,
      keepLoadedUntilExit: false,
    });
    await defaultRunner.preparePages?.([page], new AbortController().signal);
    expect(mocks.disposeCachedKoharuLayoutSessions).toHaveBeenCalledTimes(1);
    await defaultRunner.dispose?.();
  });

  it("skips disposeBubbleLayoutSessions after an inpainting job when keepLoadedUntilExit is true", async () => {
    const page = makePage();
    const chapters = new Map([[makeChapter(page).id, makeChapter(page)]]);
    const disposeRunner = vi.fn(async () => undefined);
    const createRunner = vi.fn(() => ({
      preparePages: vi.fn(async () => undefined),
      dispose: disposeRunner,
      runPage: vi.fn(async () => ({ patches: [] })),
    }));
    const runtime = makeRuntime(chapters, createRunner);
    const settings = resolveDefaultAppSettings();
    settings.inpainting = {
      ...settings.inpainting,
      model: "flux-klein",
      keepLoadedUntilExit: true,
    };
    runtime.getSettings = vi.fn(async () => settings);

    const { startInpaintingJob } =
      await import("../src/main/jobs/inpaintingJobs");
    const result = await startInpaintingJob(
      makeContext([]),
      {
        chapterId: makeChapter(page).id,
        mode: "page-pattern",
        pageId: page.id,
      },
      runtime,
    );

    expect(result.status).toBe("completed");
    expect(createRunner).toHaveBeenCalledWith(
      expect.objectContaining({ keepLoadedUntilExit: true }),
    );
    expect(runtime.disposeBubbleLayoutSessions).not.toHaveBeenCalled();
    expect(disposeRunner).toHaveBeenCalledOnce();
  });

  it("tracks keepLoadedUntilExit preference and disposes companion models when turned off", async () => {
    const {
      disposeAllResidentModels,
      isKeepModelsResidentEnabled,
      registerResidentCompanionDisposer,
      setKeepModelsResidentPreference,
    } = await import("../src/main/inpainting/inpaintingEnginePool");
    const companionDispose = vi.fn(async () => true);
    registerResidentCompanionDisposer(companionDispose);

    setKeepModelsResidentPreference(true);
    expect(isKeepModelsResidentEnabled()).toBe(true);

    const disposed = await disposeAllResidentModels("settings-changed");
    expect(disposed).toBe(true);
    expect(companionDispose).toHaveBeenCalledWith("settings-changed");
    expect(isKeepModelsResidentEnabled()).toBe(false);
  });
});
