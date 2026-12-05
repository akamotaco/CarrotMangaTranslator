import type { OcrPipeline } from "../../shared/settingsTypes";
import { parseRocmArch } from "../amdRocmTargets";
import type { DetectedGpuInfo } from "../gpuInfo";

const SUPPORTED_WINDOWS_ROCM_OCR_ARCHES = new Set([
  "gfx1100",
  "gfx1101",
  "gfx1200",
  "gfx1201",
]);

const SUPPORTED_HAYAI_EXTRA_ROCM_ARCHES = new Set(["gfx1102", "gfx1151"]);

const SUPPORTED_HAYAI_EXTRA_NAME_PATTERN =
  /\brx\s*7600(?:m|s)?\b|\bven_1002&dev_7480\b|\bryzen\s+ai\s+max\b|\bstrix\s+halo\b|\bradeon\s+80(50|60)s\b/;

const SUPPORTED_WINDOWS_ROCM_OCR_NAME_PATTERNS: RegExp[] = [
  // gfx1100/gfx1101 discrete cards. RX 7600/7650 (gfx1102) and Radeon
  // 740M/760M/780M (gfx1103) are intentionally absent. The trailing \b keeps
  // mobile gfx1102 parts like "RX 7700S" from matching.
  /\b(rx\s*)?7(700|800|900)(\s*(xt|xtx|gre|m))?\b/,
  /\b(?:radeon\s+)?(?:pro\s*)?w7(700|800|900)\b/,
  /\b(?:amd\s+)?(?:radeon\s+)?(?:pro\s+)?v\s*710(?:\s*mxgpu)?(?:[-\s]\d+q)?\b/,
  /\bven_1002&dev_746[01]\b/,
  // gfx1200/gfx1201 (RX 9000 / AI PRO R9700).
  /\b(rx\s*)?90(60|70)(\s*(xt|gre))?\b/,
  /\b(?:amd\s+)?(?:radeon\s+)?(?:ai\s+)?pro\s+r\s*9700\b/,
];

function supportsRocmArch(arch: string, pipeline: OcrPipeline): boolean {
  const baseArch = arch.match(/^gfx[0-9a-f]+/)?.[0] ?? arch;
  return (
    SUPPORTED_WINDOWS_ROCM_OCR_ARCHES.has(baseArch) ||
    (pipeline === "hayai" && SUPPORTED_HAYAI_EXTRA_ROCM_ARCHES.has(baseArch))
  );
}

export function supportsWindowsRocmOcrGpu(
  info: DetectedGpuInfo | null,
  pipeline: OcrPipeline,
): boolean {
  if (!info || info.vendor !== "amd") {
    return false;
  }
  const arch = parseRocmArch(String(info.rocmArch ?? ""));
  if (arch) {
    return supportsRocmArch(arch, pipeline);
  }
  if (pipeline === "hayai" && info.rocmTarget === "gfx1151") {
    return true;
  }
  const name = String(info.name ?? "")
    .toLowerCase()
    .replace(/[™®]|\((?:tm|r)\)/g, " ");
  // Windows can report just the adapter name or PCI ID before HIP is installed.
  if (pipeline === "hayai" && SUPPORTED_HAYAI_EXTRA_NAME_PATTERN.test(name)) {
    return true;
  }
  return SUPPORTED_WINDOWS_ROCM_OCR_NAME_PATTERNS.some((pattern) =>
    pattern.test(name),
  );
}
