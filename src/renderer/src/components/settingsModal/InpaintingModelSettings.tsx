import type { IntelGpuSupport } from "../../../../shared/intelHardware";
import React from "react";
import { ControlTooltip } from "../ui/ControlTooltip";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import type {
  InpaintingModel,
  QwenMode,
} from "../../../../shared/settingsTypes";
import { INPAINTING_MODEL_OPTIONS } from "../settingsOptions";
import { CheckboxField } from "../ui/CheckboxField";
import { Button } from "../ui/Button";

export type InpaintingModelSettingsProps = {
  allowUnsafeLowMemoryFlux: boolean;
  clearTestState: () => void;
  controlsBusy: boolean;
  inpaintingModel: InpaintingModel;
  qwenMode?: QwenMode;
  setAllowUnsafeLowMemoryFlux: React.Dispatch<React.SetStateAction<boolean>>;
  setInpaintingModel: React.Dispatch<React.SetStateAction<InpaintingModel>>;
  unifiedMemoryMb: number | null;
  usesAppleHardware: boolean;
  supportsQwenMetal?: boolean;
  usesNvidiaHardware: boolean;
  intel?: IntelGpuSupport;
  usesAmdHardware?: boolean;
};

export function InpaintingModelSettings(
  props: InpaintingModelSettingsProps,
): React.JSX.Element {
  const { t } = useTranslation("components");
  return (
    <div className="settings-field-stack">
      <span>{t("settings.hardware.inpaintingModel")}</span>
      <div
        className="settings-preset-group"
        role="group"
        aria-label={t("settings.hardware.inpaintingModel")}
      >
        {INPAINTING_MODEL_OPTIONS.map((option) => (
          <InpaintingModelButton key={option.id} option={option} {...props} />
        ))}
      </div>
      <FluxMemoryWarning {...props} />
    </div>
  );
}

export function InpaintingUnloadToggle({
  clearTestState,
  controlsBusy,
  keepInpaintingModelLoaded = false,
  setKeepInpaintingModelLoaded,
}: {
  clearTestState: () => void;
  controlsBusy: boolean;
  keepInpaintingModelLoaded?: boolean;
  setKeepInpaintingModelLoaded?: React.Dispatch<React.SetStateAction<boolean>>;
}): React.JSX.Element {
  const { t } = useTranslation("components");
  return (
    <div className="settings-field-stack">
      <span>{t("settings.hardware.inpaintingUnloadPolicy")}</span>
      <ControlTooltip floating content={t("settings.hardware.inpaintingUnloadHint")}>
        <CheckboxField
          variant="switch"
          checked={keepInpaintingModelLoaded}
          disabled={controlsBusy}
          label={t(
            keepInpaintingModelLoaded
              ? "settings.hardware.inpaintingUnloadOnExit"
              : "settings.hardware.inpaintingUnloadImmediate",
          )}
          onCheckedChange={(checked) => {
            clearTestState();
            setKeepInpaintingModelLoaded?.(checked);
          }}
        />
      </ControlTooltip>
    </div>
  );
}

function InpaintingModelButton({
  allowUnsafeLowMemoryFlux,
  clearTestState,
  controlsBusy,
  inpaintingModel,
  option,
  qwenMode,
  setAllowUnsafeLowMemoryFlux,
  setInpaintingModel,
  unifiedMemoryMb,
  usesAppleHardware,
  usesNvidiaHardware,
  usesAmdHardware,
  intel,
  supportsQwenMetal,
}: InpaintingModelSettingsProps & {
  option: (typeof INPAINTING_MODEL_OPTIONS)[number];
}): React.JSX.Element {
  const { t } = useTranslation("components");
  const isQwenTurbo = option.id === "qwen-image-2.1" && qwenMode === "turbo";
  const labelKey = isQwenTurbo
    ? "settings.options.inpaintingModels.qwenTurbo.label"
    : option.labelKey;
  const descriptionKey = isQwenTurbo
    ? "settings.options.inpaintingModels.qwenTurbo.description"
    : option.descriptionKey;
  return (
    <ControlTooltip floating content={t(descriptionKey)}>
      <Button
        type="button"
        className={`settings-preset-button ${inpaintingModel === option.id ? "active" : ""}`}
        disabled={
          controlsBusy ||
          (option.id === "qwen-image-2.1" &&
            !(
              (usesAppleHardware && supportsQwenMetal !== false) ||
              usesNvidiaHardware ||
              usesAmdHardware ||
              intel?.vulkan
            ))
        }
        aria-pressed={inpaintingModel === option.id}
        onClick={() => {
          if (
            option.id === "flux-klein" &&
            needsFluxOverride(usesAppleHardware, unifiedMemoryMb) &&
            !allowUnsafeLowMemoryFlux
          ) {
            if (!confirmFluxRisk(t, unifiedMemoryMb)) return;
            setAllowUnsafeLowMemoryFlux(true);
          } else if (option.id !== "flux-klein") {
            setAllowUnsafeLowMemoryFlux(false);
          }
          clearTestState();
          setInpaintingModel(option.id);
        }}
        variant="bare"
      >
        {t(labelKey)}
      </Button>
    </ControlTooltip>
  );
}

function FluxMemoryWarning(
  props: InpaintingModelSettingsProps,
): React.JSX.Element | null {
  const { t } = useTranslation("components");
  if (
    props.inpaintingModel !== "flux-klein" ||
    !needsFluxOverride(props.usesAppleHardware, props.unifiedMemoryMb)
  ) {
    return null;
  }
  return (
    <CheckboxField
      className="inline-toggle mac-alpha-memory-warning"
      checked={props.allowUnsafeLowMemoryFlux}
      label={t("settings.hardware.fluxLowMemoryOverride", {
        available: formatMemoryGb(props.unifiedMemoryMb ?? 0),
      })}
      onCheckedChange={(checked) => {
        if (checked && !confirmFluxRisk(t, props.unifiedMemoryMb)) return;
        props.setAllowUnsafeLowMemoryFlux(checked);
      }}
    />
  );
}

function needsFluxOverride(
  usesAppleHardware: boolean,
  unifiedMemoryMb: number | null,
): boolean {
  return usesAppleHardware && (unifiedMemoryMb ?? 0) < 16 * 1024;
}

function confirmFluxRisk(
  t: TFunction<"components">,
  unifiedMemoryMb: number | null,
): boolean {
  return window.confirm(
    t("settings.hardware.fluxLowMemoryConfirm", {
      available: formatMemoryGb(unifiedMemoryMb ?? 0),
    }),
  );
}

function formatMemoryGb(memoryMb: number): string {
  return `${Math.round((memoryMb / 1024) * 10) / 10} GB`;
}
