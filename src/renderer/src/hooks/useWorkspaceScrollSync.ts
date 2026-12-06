import React from "react";
import type {
  WorkspaceFitMode,
  WorkspaceScrollOrigin,
} from "../lib/workspaceZoom";

type MutableValueRef<T> = { current: T };

type UseWorkspaceScrollSyncOptions = {
  fitMode: WorkspaceFitMode;
  fitRequestId: number;
  layoutReady: boolean;
  pageFits: boolean;
  scrollOrigin: WorkspaceScrollOrigin | null;
  pageId: string | null;
  renderedImagePageId: string | null;
  workspacePanelRef: React.RefObject<HTMLElement | null>;
};

type WorkspaceScrollSyncInput = UseWorkspaceScrollSyncOptions & {
  lastFitModeRef: MutableValueRef<WorkspaceFitMode>;
  lastFitRequestIdRef: MutableValueRef<number>;
  lastResetPageIdRef: MutableValueRef<string | null>;
  lastScrollOriginRef: MutableValueRef<
    (WorkspaceScrollOrigin & { pageId: string }) | null
  >;
  pendingLayoutRetryPageIdRef: MutableValueRef<string | null>;
};

/**
 * Keeps the workspace scroll position aligned with the resolved layout origin
 * across page switches, explicit fit-mode changes, and initial scrollbar
 * layout passes without overriding a deliberate user pan or zoom anchor.
 */
export function useWorkspaceScrollSync({
  fitMode,
  fitRequestId,
  layoutReady,
  pageFits,
  scrollOrigin,
  pageId,
  renderedImagePageId,
  workspacePanelRef,
}: UseWorkspaceScrollSyncOptions): void {
  const lastResetPageIdRef = React.useRef<string | null>(null);
  const lastFitModeRef = React.useRef<WorkspaceFitMode>(fitMode);
  const lastFitRequestIdRef = React.useRef<number>(fitRequestId);
  const pendingLayoutRetryPageIdRef = React.useRef<string | null>(null);
  const lastScrollOriginRef = React.useRef<
    (WorkspaceScrollOrigin & { pageId: string }) | null
  >(null);

  React.useLayoutEffect(() => {
    syncWorkspaceScroll({
      fitMode,
      fitRequestId,
      lastFitModeRef,
      lastFitRequestIdRef,
      lastResetPageIdRef,
      lastScrollOriginRef,
      layoutReady,
      pageFits,
      pageId,
      pendingLayoutRetryPageIdRef,
      renderedImagePageId,
      scrollOrigin,
      workspacePanelRef,
    });
  }, [
    fitMode,
    fitRequestId,
    layoutReady,
    pageFits,
    pageId,
    renderedImagePageId,
    scrollOrigin,
    workspacePanelRef,
  ]);
}

function syncWorkspaceScroll(input: WorkspaceScrollSyncInput): void {
  if (!input.pageId) {
    clearWorkspaceScrollSync(input);
    return;
  }
  if (input.renderedImagePageId !== input.pageId) return;
  if (!shouldSyncWorkspaceScroll(input, input.pageId)) {
    if (input.pageFits) {
      resetFittedWorkspaceScroll(input, input.pageId);
    }
    return;
  }
  const panel = input.workspacePanelRef.current;
  const targetOrigin = input.pageFits ? { x: 0, y: 0 } : input.scrollOrigin;
  if (panel) {
    panel.scrollTop = targetOrigin?.y ?? 0;
    panel.scrollLeft = targetOrigin?.x ?? 0;
  }
  recordWorkspaceScrollSync(input, input.pageId, targetOrigin);
}

function resetFittedWorkspaceScroll(
  input: WorkspaceScrollSyncInput,
  pageId: string,
): void {
  const panel = input.workspacePanelRef.current;
  if (panel) {
    panel.scrollTop = 0;
    panel.scrollLeft = 0;
  }
  input.lastScrollOriginRef.current = { x: 0, y: 0, pageId };
}

function clearWorkspaceScrollSync(input: WorkspaceScrollSyncInput): void {
  input.lastResetPageIdRef.current = null;
  input.lastFitModeRef.current = input.fitMode;
  input.lastFitRequestIdRef.current = input.fitRequestId;
  input.pendingLayoutRetryPageIdRef.current = null;
  input.lastScrollOriginRef.current = null;
}

function shouldSyncWorkspaceScroll(
  input: WorkspaceScrollSyncInput,
  pageId: string,
): boolean {
  if (input.lastResetPageIdRef.current !== pageId) return true;
  if (
    input.lastFitModeRef.current !== input.fitMode ||
    input.lastFitRequestIdRef.current !== input.fitRequestId
  ) {
    return true;
  }
  if (
    input.layoutReady &&
    input.pendingLayoutRetryPageIdRef.current === pageId
  ) {
    return true;
  }
  return didWorkspaceScrollOriginChange(input, pageId);
}

function didWorkspaceScrollOriginChange(
  input: WorkspaceScrollSyncInput,
  pageId: string,
): boolean {
  if (!input.layoutReady || !input.scrollOrigin) return false;
  const previous = input.lastScrollOriginRef.current;
  if (!previous || previous.pageId !== pageId) return false;
  const originChanged =
    previous.x !== input.scrollOrigin.x || previous.y !== input.scrollOrigin.y;
  if (!originChanged) return false;
  const panel = input.workspacePanelRef.current;
  if (!panel) return true;
  // Follow a layout-origin change only while the camera is still at the last
  // origin that this hook set. A zoom anchor or a user pan deliberately moves
  // away from that point; a later ResizeObserver pass (for example when
  // scrollbars appear) must not overwrite that camera position.
  return (
    Math.abs(panel.scrollLeft - previous.x) <= 1 &&
    Math.abs(panel.scrollTop - previous.y) <= 1
  );
}

function recordWorkspaceScrollSync(
  input: WorkspaceScrollSyncInput,
  pageId: string,
  targetOrigin: WorkspaceScrollOrigin | null,
): void {
  input.lastResetPageIdRef.current = pageId;
  input.lastFitModeRef.current = input.fitMode;
  input.lastFitRequestIdRef.current = input.fitRequestId;
  input.pendingLayoutRetryPageIdRef.current = input.layoutReady ? null : pageId;
  input.lastScrollOriginRef.current =
    input.layoutReady && targetOrigin ? { ...targetOrigin, pageId } : null;
}
