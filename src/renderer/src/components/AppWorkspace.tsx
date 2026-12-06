import React from "react";
import { useTranslation } from "react-i18next";

import { StageToolbar } from "./StageToolbar";
import { useWorkspaceZoomStyle } from "../hooks/useWorkspaceZoomStyle";
import { useEventCallback } from "../hooks/useEventCallback";
import { useMiddleButtonPan } from "../hooks/useMiddleButtonPan";
import { useWorkspaceScrollSync } from "../hooks/useWorkspaceScrollSync";
import type { AppWorkspaceProps } from "./appWorkspaceTypes";
import { BubbleLayoutContextBar } from "./BubbleLayoutContextBar";
import { WorkspaceContent } from "./WorkspaceContent";
import { WorkspaceRadialMenu } from "./WorkspaceRadialMenu";
import { useWorkspaceZoomController } from "../hooks/useWorkspaceZoomController";

export function AppWorkspace(props: AppWorkspaceProps): React.JSX.Element {
  const { t } = useTranslation("components");
  const { onEffectiveScaleChange, workspacePanelRef } = props;
  const stableActions = useStableWorkspaceActions(props);
  const zoomStyle = useWorkspaceZoomStyle({
    containerRef: workspacePanelRef,
    fitMode: props.workspaceFitMode,
    imageRef: props.imageRef,
    imageRevision: props.selectedPageImageDataUrl,
    page: props.selectedPage,
    zoom: props.workspaceZoom,
  });
  React.useLayoutEffect(() => {
    if (zoomStyle.effectiveScale !== null) {
      onEffectiveScaleChange?.(zoomStyle.effectiveScale);
    }
  }, [onEffectiveScaleChange, zoomStyle.effectiveScale]);
  useWorkspaceScrollSync({
    fitMode: props.workspaceFitMode,
    fitRequestId: props.workspaceFitRequestId ?? 0,
    layoutReady: zoomStyle.effectiveScale !== null,
    pageFits: zoomStyle.pageFits,
    scrollOrigin: zoomStyle.scrollOrigin,
    pageId: props.selectedPage?.id ?? null,
    renderedImagePageId: props.selectedPageImagePageId,
    workspacePanelRef,
  });
  useWorkspaceZoomController({
    controllerRef: props.workspaceZoomControllerRef,
    fitMode: props.workspaceFitMode,
    fitRequestId: props.workspaceFitRequestId ?? 0,
    imageRef: props.imageRef,
    layoutHeight: zoomStyle.imageSize?.height ?? null,
    layoutWidth: zoomStyle.imageSize?.width ?? null,
    onChangeZoom: props.onChangeWorkspaceZoom,
    page: props.selectedPage,
    pageFits: zoomStyle.pageFits,
    panelRef: workspacePanelRef,
    selectedBlockId: props.selectedBlockId,
    selectedBlockIds: props.selectedBlockIds,
    wheelZoomSensitivityPercent: props.wheelZoomSensitivityPercent,
    zoom: props.workspaceZoom,
  });
  useMiddleButtonPan(workspacePanelRef, {
    enabled: Boolean(props.selectedPage),
  });
  const stableProps: AppWorkspaceProps = {
    ...props,
    ...stableActions,
    stageSize: zoomStyle.imageSize ?? props.stageSize,
  };
  return (
    <section className="workspace-shell">
      {props.selectedPage ? (
        <BubbleLayoutContextBar
          interactionPreviewStore={props.interactionPreviewStore}
          onApply={stableActions.onApplyBubbleLayoutDraft}
          onCancel={stableActions.onCancelBubbleLayoutDraft}
          onUndoPoint={stableActions.onUndoBubbleLayoutPoint}
        />
      ) : null}
      <WorkspaceCanvasViewport
        props={props}
        readingAreaLabel={t("workspace.readingArea")}
        stableProps={stableProps}
        zoomStyle={zoomStyle}
      />
    </section>
  );
}

function WorkspaceCanvasViewport({
  props,
  readingAreaLabel,
  stableProps,
  zoomStyle,
}: {
  props: AppWorkspaceProps;
  readingAreaLabel: string;
  stableProps: AppWorkspaceProps;
  zoomStyle: ReturnType<typeof useWorkspaceZoomStyle>;
}): React.JSX.Element {
  const { workspacePanelRef } = props;
  const lockFitScroll = zoomStyle.pageFits;
  return (
    <div className="workspace-canvas-viewport">
      <div
        ref={workspacePanelRef as React.RefObject<HTMLDivElement | null>}
        className={`workspace ${zoomStyle.className} ${lockFitScroll ? "is-fit-scroll-locked" : ""}`.trim()}
        style={zoomStyle.style}
        tabIndex={0}
        aria-label={readingAreaLabel}
        onPointerDownCapture={() => workspacePanelRef.current?.focus()}
      >
        <WorkspaceContent {...stableProps} />
      </div>
      {props.selectedPage ? <WorkspaceCanvasChrome props={props} /> : null}
      <WorkspaceRadialMenu
        canSelectNextPage={props.canSelectNextPage}
        canSelectPreviousPage={props.canSelectPreviousPage}
        effectiveScale={zoomStyle.effectiveScale}
        enabled={Boolean(props.selectedPage)}
        fitMode={props.workspaceFitMode}
        onChangeFitMode={props.onChangeWorkspaceFitMode}
        onChangeWheelZoomSensitivityPercent={
          props.onChangeWheelZoomSensitivityPercent
        }
        onSelectNextPage={props.onSelectNextPage}
        onSelectPreviousPage={props.onSelectPreviousPage}
        wheelZoomSensitivityPercent={props.wheelZoomSensitivityPercent}
        workspacePanelRef={workspacePanelRef}
        workspaceZoom={props.workspaceZoom}
      />
    </div>
  );
}

function WorkspaceCanvasChrome({
  props,
}: {
  props: AppWorkspaceProps;
}): React.JSX.Element {
  return (
    <StageToolbar
      bubbleLayoutAvailable={hasSelectedBubbleLayoutTarget(props)}
      brushColor={props.brushColor}
      disabled={!props.selectedPage}
      hidden={props.stageToolbarHidden}
      lastRetouchTool={props.lastRetouchTool}
      onSelectTool={props.onSelectStageTool}
      onToggleRegionTranslation={props.onToggleRegionTranslation}
      onToggleHidden={props.onToggleStageToolbarHidden}
      regionTranslationActive={props.regionSelectionActive}
      regionTranslationAvailable={props.regionTranslationAvailable}
      tool={props.stageTool}
    />
  );
}

function hasSelectedBubbleLayoutTarget(props: AppWorkspaceProps): boolean {
  return Boolean(
    props.selectedBlockId &&
    props.selectedPage?.blocks.some(
      (block) => block.id === props.selectedBlockId,
    ),
  );
}

type WorkspaceContentActions = Pick<
  AppWorkspaceProps,
  | "onBlockPointerDown"
  | "onEditBlockText"
  | "onWarpTransformCommit"
  | "onApplyBubbleLayoutDraft"
  | "onCancelBubbleLayoutDraft"
  | "onOpenBatchImport"
  | "onOpenSettings"
  | "onOpenShareImport"
  | "onOpenTranslationSource"
  | "onStagePointerDown"
  | "onStagePointerLeave"
  | "onStagePointerMove"
  | "onStagePointerUp"
  | "onUndoBubbleLayoutPoint"
>;

function useStableWorkspaceActions(
  props: AppWorkspaceProps,
): WorkspaceContentActions {
  const onStagePointerLeave = useEventCallback(
    (event: React.PointerEvent): void => {
      props.onStagePointerLeave?.(event);
    },
  );
  const onApplyBubbleLayoutDraft = useEventCallback(
    props.onApplyBubbleLayoutDraft,
  );
  const onEditBlockText = useEventCallback(() => props.onEditBlockText?.());
  const onBlockPointerDown = useEventCallback(props.onBlockPointerDown);
  const onWarpTransformCommit = useEventCallback(
    (
      ...args: Parameters<
        NonNullable<AppWorkspaceProps["onWarpTransformCommit"]>
      >
    ) => props.onWarpTransformCommit?.(...args),
  );
  const onCancelBubbleLayoutDraft = useEventCallback(
    props.onCancelBubbleLayoutDraft,
  );
  const onOpenBatchImport = useEventCallback(props.onOpenBatchImport);
  const onOpenSettings = useEventCallback(props.onOpenSettings);
  const onOpenShareImport = useEventCallback(props.onOpenShareImport);
  const onOpenTranslationSource = useEventCallback(
    props.onOpenTranslationSource,
  );
  const onStagePointerDown = useEventCallback(props.onStagePointerDown);
  const onStagePointerMove = useEventCallback(props.onStagePointerMove);
  const onStagePointerUp = useEventCallback(props.onStagePointerUp);
  const onUndoBubbleLayoutPoint = useEventCallback(
    props.onUndoBubbleLayoutPoint,
  );
  return React.useMemo(
    () => ({
      onApplyBubbleLayoutDraft,
      onBlockPointerDown,
      onEditBlockText,
      onWarpTransformCommit,
      onCancelBubbleLayoutDraft,
      onOpenBatchImport,
      onOpenSettings,
      onOpenShareImport,
      onOpenTranslationSource,
      onStagePointerDown,
      onStagePointerLeave,
      onStagePointerMove,
      onStagePointerUp,
      onUndoBubbleLayoutPoint,
    }),
    [
      onApplyBubbleLayoutDraft,
      onBlockPointerDown,
      onEditBlockText,
      onCancelBubbleLayoutDraft,
      onOpenBatchImport,
      onOpenSettings,
      onOpenShareImport,
      onOpenTranslationSource,
      onStagePointerDown,
      onStagePointerLeave,
      onStagePointerMove,
      onStagePointerUp,
      onUndoBubbleLayoutPoint,
      onWarpTransformCommit,
    ],
  );
}
