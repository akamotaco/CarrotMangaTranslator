import { useEffect, useRef, type RefObject } from "react";
import {
  capturePointerSafely,
  releasePointerCaptureSafely,
} from "./workspacePointerCapture";

type MiddlePanState = {
  frameId: number | null;
  latestClientX: number;
  latestClientY: number;
  pointerId: number;
  startClientX: number;
  startClientY: number;
  startScrollLeft: number;
  startScrollTop: number;
};

type UseMiddleButtonPanOptions = {
  enabled?: boolean;
};

/**
 * Enables image-editor-style middle-mouse grab panning on a scrollable viewport
 * while suppressing Chromium's native middle-click autoscroll indicator.
 */
export function useMiddleButtonPan(
  viewportRef: RefObject<HTMLElement | null>,
  options: UseMiddleButtonPanOptions = {},
): void {
  const { enabled = true } = options;
  const panRef = useRef<MiddlePanState | null>(null);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport || !enabled) {
      finishMiddlePan(panRef, viewportRef.current);
      return;
    }
    return attachMiddleButtonPanListeners(viewport, panRef);
  }, [enabled, viewportRef]);
}

function attachMiddleButtonPanListeners(
  viewport: HTMLElement,
  panRef: RefObject<MiddlePanState | null>,
): () => void {
  const onMouseDown = (event: MouseEvent): void => {
    if (isMiddlePanStart(event)) event.preventDefault();
  };
  const onAuxClick = (event: MouseEvent): void => {
    if (event.button === 1) event.preventDefault();
  };
  const onPointerDown = (event: PointerEvent): void => {
    startMiddlePan(event, viewport, panRef);
  };
  const onPointerMove = (event: PointerEvent): void => {
    moveMiddlePan(event, viewport, panRef);
  };
  const onPointerEnd = (event: PointerEvent): void => {
    endMiddlePan(event, viewport, panRef);
  };
  const onRelease = (): void => {
    finishMiddlePan(panRef, viewport);
  };

  viewport.addEventListener("mousedown", onMouseDown, true);
  viewport.addEventListener("auxclick", onAuxClick, true);
  viewport.addEventListener("pointerdown", onPointerDown, true);
  viewport.addEventListener("lostpointercapture", onRelease);
  window.addEventListener("pointermove", onPointerMove, true);
  window.addEventListener("pointerup", onPointerEnd, true);
  window.addEventListener("pointercancel", onPointerEnd, true);
  window.addEventListener("blur", onRelease);

  return () => {
    viewport.removeEventListener("mousedown", onMouseDown, true);
    viewport.removeEventListener("auxclick", onAuxClick, true);
    viewport.removeEventListener("pointerdown", onPointerDown, true);
    viewport.removeEventListener("lostpointercapture", onRelease);
    window.removeEventListener("pointermove", onPointerMove, true);
    window.removeEventListener("pointerup", onPointerEnd, true);
    window.removeEventListener("pointercancel", onPointerEnd, true);
    window.removeEventListener("blur", onRelease);
    finishMiddlePan(panRef, viewport);
  };
}

function startMiddlePan(
  event: PointerEvent,
  viewport: HTMLElement,
  panRef: RefObject<MiddlePanState | null>,
): void {
  if (!isMiddlePanStart(event)) return;
  finishMiddlePan(panRef, viewport);
  event.preventDefault();
  event.stopPropagation();
  if (viewport.tabIndex >= 0) {
    viewport.focus({ preventScroll: true });
  }
  panRef.current = {
    frameId: null,
    latestClientX: event.clientX,
    latestClientY: event.clientY,
    pointerId: event.pointerId,
    startClientX: event.clientX,
    startClientY: event.clientY,
    startScrollLeft: viewport.scrollLeft,
    startScrollTop: viewport.scrollTop,
  };
  viewport.dataset.middlePanning = "true";
  capturePointerSafely(viewport, event.pointerId);
}

function moveMiddlePan(
  event: PointerEvent,
  viewport: HTMLElement,
  panRef: RefObject<MiddlePanState | null>,
): void {
  const pan = panRef.current;
  if (!pan || event.pointerId !== pan.pointerId) return;
  event.preventDefault();
  event.stopPropagation();
  pan.latestClientX = event.clientX;
  pan.latestClientY = event.clientY;
  if (pan.frameId === null) {
    pan.frameId = requestAnimationFrame(() => {
      const active = panRef.current;
      if (!active) return;
      active.frameId = null;
      applyMiddlePanScroll(active, viewport);
    });
  }
}

function endMiddlePan(
  event: PointerEvent,
  viewport: HTMLElement,
  panRef: RefObject<MiddlePanState | null>,
): void {
  const pan = panRef.current;
  if (!pan || event.pointerId !== pan.pointerId) return;
  event.preventDefault();
  event.stopPropagation();
  pan.latestClientX = event.clientX;
  pan.latestClientY = event.clientY;
  finishMiddlePan(panRef, viewport);
}

function isMiddlePanStart(event: MouseEvent): boolean {
  if (event.button !== 1 || event.ctrlKey || event.metaKey) return false;
  return !isTextInputTarget(event.target);
}

function isTextInputTarget(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false;
  return Boolean(
    target.closest('input, textarea, select, [contenteditable="true"]'),
  );
}

function finishMiddlePan(
  panRef: RefObject<MiddlePanState | null>,
  viewport: HTMLElement | null,
): void {
  const pan = panRef.current;
  if (!pan) return;
  if (pan.frameId !== null) {
    cancelAnimationFrame(pan.frameId);
  }
  applyMiddlePanScroll(pan, viewport);
  panRef.current = null;
  releasePointerCaptureSafely(viewport, pan.pointerId);
  if (viewport) {
    delete viewport.dataset.middlePanning;
  }
}

function applyMiddlePanScroll(
  pan: MiddlePanState,
  viewport: HTMLElement | null,
): void {
  if (!viewport) return;
  viewport.scrollLeft =
    pan.startScrollLeft - (pan.latestClientX - pan.startClientX);
  viewport.scrollTop =
    pan.startScrollTop - (pan.latestClientY - pan.startClientY);
}
