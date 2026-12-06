import React from "react";
import {
  IconArrowsHorizontal,
  IconArrowsVertical,
  IconAspectRatio,
  IconChevronDown,
  IconChevronUp,
  IconFocus2,
  IconZoomIn,
  IconZoomOut,
} from "@tabler/icons-react";
import { useTranslation } from "react-i18next";
import {
  DEFAULT_WHEEL_ZOOM_SENSITIVITY_PERCENT,
  MAX_WHEEL_ZOOM_SENSITIVITY_PERCENT,
  MIN_WHEEL_ZOOM_SENSITIVITY_PERCENT,
  type WheelZoomSensitivityPercent,
} from "../../../shared/settingsTypes";
import {
  stepWheelZoomSensitivityPercent,
  type WorkspaceFitMode,
} from "../lib/workspaceZoom";
import type { RadialMenuItem } from "../hooks/useWorkspaceRadialMenu";
import { useEventCallback } from "../hooks/useEventCallback";

export type RadialSlotSpec = RadialMenuItem & {
  icon: React.JSX.Element;
  detail?: string;
};

export type UseWorkspaceRadialSlotsInput = {
  canSelectNextPage?: boolean;
  canSelectPreviousPage?: boolean;
  fitMode: WorkspaceFitMode;
  onChangeFitMode: (fitMode: WorkspaceFitMode) => void;
  onChangeWheelZoomSensitivityPercent?: (
    value: WheelZoomSensitivityPercent,
  ) => void;
  onSelectNextPage?: () => void;
  onSelectPreviousPage?: () => void;
  wheelZoomSensitivityPercent?: WheelZoomSensitivityPercent;
  workspaceZoom: number;
};

export function useWorkspaceRadialSlots(
  props: UseWorkspaceRadialSlotsInput,
): RadialSlotSpec[] {
  const { t } = useTranslation("components");
  const currentSensitivity =
    props.wheelZoomSensitivityPercent ?? DEFAULT_WHEEL_ZOOM_SENSITIVITY_PERCENT;
  const nextSensitivityUp = stepWheelZoomSensitivityPercent(
    currentSensitivity,
    "up",
  );
  const nextSensitivityDown = stepWheelZoomSensitivityPercent(
    currentSensitivity,
    "down",
  );
  const runIncreaseWheelZoom = useEventCallback(() => {
    props.onChangeWheelZoomSensitivityPercent?.(nextSensitivityUp);
  });
  const runDecreaseWheelZoom = useEventCallback(() => {
    props.onChangeWheelZoomSensitivityPercent?.(nextSensitivityDown);
  });
  const runPreviousPage = useEventCallback(() => {
    props.onSelectPreviousPage?.();
  });
  const runNextPage = useEventCallback(() => {
    props.onSelectNextPage?.();
  });
  const runFitMode = useEventCallback((mode: WorkspaceFitMode) => {
    props.onChangeFitMode(mode);
  });

  return buildWorkspaceRadialSlots({
    atBaseZoom: Math.abs(props.workspaceZoom - 1) < 0.005,
    canAdjustWheelZoom: Boolean(props.onChangeWheelZoomSensitivityPercent),
    canSelectNextPage: Boolean(
      props.onSelectNextPage && props.canSelectNextPage,
    ),
    canSelectPreviousPage: Boolean(
      props.onSelectPreviousPage && props.canSelectPreviousPage,
    ),
    currentSensitivity,
    fitMode: props.fitMode,
    nextSensitivityDown,
    nextSensitivityUp,
    runDecreaseWheelZoom,
    runFitMode,
    runIncreaseWheelZoom,
    runNextPage,
    runPreviousPage,
    t,
  });
}

type BuildRadialSlotsInput = {
  atBaseZoom: boolean;
  canAdjustWheelZoom: boolean;
  canSelectNextPage: boolean;
  canSelectPreviousPage: boolean;
  currentSensitivity: WheelZoomSensitivityPercent;
  fitMode: WorkspaceFitMode;
  nextSensitivityDown: WheelZoomSensitivityPercent;
  nextSensitivityUp: WheelZoomSensitivityPercent;
  runDecreaseWheelZoom: () => void;
  runFitMode: (fitMode: WorkspaceFitMode) => void;
  runIncreaseWheelZoom: () => void;
  runNextPage: () => void;
  runPreviousPage: () => void;
  t: ReturnType<typeof useTranslation<"components">>["t"];
};

function buildWorkspaceRadialSlots(
  input: BuildRadialSlotsInput,
): RadialSlotSpec[] {
  const { atBaseZoom, fitMode, runFitMode, t } = input;
  return [
    {
      direction: "n",
      label: t("sidebar.previousPage"),
      icon: <IconChevronUp size={18} stroke={2.1} aria-hidden="true" />,
      disabled: !input.canSelectPreviousPage,
      onSelect: input.runPreviousPage,
    },
    {
      direction: "ne",
      label: t("workspace.view.actual"),
      shortLabel: "100%",
      icon: <IconAspectRatio size={17} stroke={2} aria-hidden="true" />,
      current: fitMode === "actual" && atBaseZoom,
      onSelect: () => runFitMode("actual"),
    },
    buildWheelZoomRatioSlot(input, "e"),
    {
      direction: "se",
      label: t("workspace.view.height"),
      icon: <IconArrowsVertical size={17} stroke={2} aria-hidden="true" />,
      current: fitMode === "height" && atBaseZoom,
      onSelect: () => runFitMode("height"),
    },
    {
      direction: "s",
      label: t("sidebar.nextPage"),
      icon: <IconChevronDown size={18} stroke={2.1} aria-hidden="true" />,
      disabled: !input.canSelectNextPage,
      onSelect: input.runNextPage,
    },
    {
      direction: "sw",
      label: t("workspace.view.width"),
      icon: <IconArrowsHorizontal size={17} stroke={2} aria-hidden="true" />,
      current: fitMode === "width" && atBaseZoom,
      onSelect: () => runFitMode("width"),
    },
    buildWheelZoomRatioSlot(input, "w"),
    {
      direction: "nw",
      label: t("workspace.view.contain"),
      icon: <IconFocus2 size={17} stroke={2} aria-hidden="true" />,
      current: fitMode === "contain" && atBaseZoom,
      onSelect: () => runFitMode("contain"),
    },
  ];
}

function buildWheelZoomRatioSlot(
  input: BuildRadialSlotsInput,
  direction: "e" | "w",
): RadialSlotSpec {
  const isIncrease = direction === "e";
  const next = isIncrease ? input.nextSensitivityUp : input.nextSensitivityDown;
  const boundReached = isIncrease
    ? input.currentSensitivity >= MAX_WHEEL_ZOOM_SENSITIVITY_PERCENT
    : input.currentSensitivity <= MIN_WHEEL_ZOOM_SENSITIVITY_PERCENT;
  return {
    direction,
    label: input.t(
      isIncrease
        ? "workspace.view.wheelZoomStepIncrease"
        : "workspace.view.wheelZoomStepDecrease",
    ),
    shortLabel: input.t(
      isIncrease
        ? "workspace.view.wheelZoomStepIncreaseShort"
        : "workspace.view.wheelZoomStepDecreaseShort",
    ),
    detail: `${input.currentSensitivity}% → ${next}%`,
    icon: isIncrease ? (
      <IconZoomIn size={18} stroke={2} aria-hidden="true" />
    ) : (
      <IconZoomOut size={18} stroke={2} aria-hidden="true" />
    ),
    disabled: !input.canAdjustWheelZoom || boundReached,
    onSelect: isIncrease
      ? input.runIncreaseWheelZoom
      : input.runDecreaseWheelZoom,
  };
}
