import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type RefObject,
} from "react";
import {
  clampRadialMenuCenter,
  resolveRadialDirection,
  resolveRadialPointerAngleDeg,
  type RadialDirection,
} from "../lib/radialMenuGeometry";
import {
  capturePointerSafely,
  releasePointerCaptureSafely,
} from "./workspacePointerCapture";

export type RadialMenuItem = {
  direction: RadialDirection;
  label: string;
  shortLabel?: string;
  disabled?: boolean;
  current?: boolean;
  onSelect: () => void;
};

export type RadialMenuSession = {
  centerX: number;
  centerY: number;
  activeDirection: RadialDirection | null;
  pointerAngleDeg: number | null;
};

type ActiveRadialGesture = {
  pointerId: number;
  centerX: number;
  centerY: number;
  activeDirection: RadialDirection | null;
};

type UseWorkspaceRadialMenuOptions = {
  enabled: boolean;
  items: readonly RadialMenuItem[];
  viewportRef: RefObject<HTMLElement | null>;
};

const CONTEXT_MENU_SUPPRESS_MS = 400;

/**
 * Opens an 8-way radial wheel menu while holding the right mouse button on the
 * workspace viewport and executes the highlighted sector on release.
 * Alt+Right-Drag (brush radius resize) and modified clicks are left untouched.
 */
export function useWorkspaceRadialMenu({
  enabled,
  items,
  viewportRef,
}: UseWorkspaceRadialMenuOptions): RadialMenuSession | null {
  const [session, setSession] = useState<RadialMenuSession | null>(null);
  const gestureRef = useRef<ActiveRadialGesture | null>(null);
  const suppressContextUntilRef = useRef(0);
  const itemsRef = useRef(items);
  useLayoutEffect(() => {
    itemsRef.current = items;
  }, [items]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport || !enabled) {
      closeRadialGesture(gestureRef, viewportRef.current, setSession);
      return;
    }
    return attachRadialMenuListeners({
      gestureRef,
      itemsRef,
      setSession,
      suppressContextUntilRef,
      viewport,
    });
  }, [enabled, viewportRef]);

  return session;
}

type RadialListenerDeps = {
  gestureRef: RefObject<ActiveRadialGesture | null>;
  itemsRef: RefObject<readonly RadialMenuItem[]>;
  setSession: (next: RadialMenuSession | null) => void;
  suppressContextUntilRef: RefObject<number>;
  viewport: HTMLElement;
};

function attachRadialMenuListeners(deps: RadialListenerDeps): () => void {
  const { gestureRef, setSession, suppressContextUntilRef, viewport } = deps;

  const onContextMenu = (event: MouseEvent): void => {
    if (
      gestureRef.current ||
      Date.now() <= suppressContextUntilRef.current ||
      isPlainRightClick(event)
    ) {
      event.preventDefault();
    }
  };
  const onPointerDown = (event: PointerEvent): void => {
    handleRadialPointerDown(event, deps);
  };
  const onWindowPointerDown = (event: PointerEvent): void => {
    if (gestureRef.current && event.pointerId !== gestureRef.current.pointerId) {
      closeRadialGesture(gestureRef, viewport, setSession);
    }
  };
  const onPointerMove = (event: PointerEvent): void => {
    handleRadialPointerMove(event, deps);
  };
  const onPointerUp = (event: PointerEvent): void => {
    handleRadialPointerUp(event, deps);
  };
  const onCancel = (): void => {
    closeRadialGesture(gestureRef, viewport, setSession);
  };
  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.key === "Escape" && gestureRef.current) {
      event.preventDefault();
      event.stopPropagation();
      closeRadialGesture(gestureRef, viewport, setSession);
    }
  };

  viewport.addEventListener("pointerdown", onPointerDown, true);
  viewport.addEventListener("contextmenu", onContextMenu, true);
  viewport.addEventListener("lostpointercapture", onCancel);
  window.addEventListener("contextmenu", onContextMenu, true);
  window.addEventListener("pointerdown", onWindowPointerDown, true);
  window.addEventListener("pointermove", onPointerMove, true);
  window.addEventListener("pointerup", onPointerUp, true);
  window.addEventListener("pointercancel", onCancel, true);
  window.addEventListener("keydown", onKeyDown, true);
  window.addEventListener("blur", onCancel);

  return () => {
    viewport.removeEventListener("pointerdown", onPointerDown, true);
    viewport.removeEventListener("contextmenu", onContextMenu, true);
    viewport.removeEventListener("lostpointercapture", onCancel);
    window.removeEventListener("contextmenu", onContextMenu, true);
    window.removeEventListener("pointerdown", onWindowPointerDown, true);
    window.removeEventListener("pointermove", onPointerMove, true);
    window.removeEventListener("pointerup", onPointerUp, true);
    window.removeEventListener("pointercancel", onCancel, true);
    window.removeEventListener("keydown", onKeyDown, true);
    window.removeEventListener("blur", onCancel);
    closeRadialGesture(gestureRef, viewport, setSession);
  };
}

function handleRadialPointerDown(
  event: PointerEvent,
  deps: RadialListenerDeps,
): void {
  if (!isPlainRightClick(event) || isTextInputTarget(event.target)) return;
  const { gestureRef, setSession, suppressContextUntilRef, viewport } = deps;
  closeRadialGesture(gestureRef, viewport, setSession);
  event.preventDefault();
  event.stopPropagation();
  suppressContextUntilRef.current = Date.now() + CONTEXT_MENU_SUPPRESS_MS;
  const center = clampRadialMenuCenter(
    event.clientX,
    event.clientY,
    window.innerWidth,
    window.innerHeight,
  );
  gestureRef.current = {
    pointerId: event.pointerId,
    centerX: center.x,
    centerY: center.y,
    activeDirection: null,
  };
  setSession({
    centerX: center.x,
    centerY: center.y,
    activeDirection: null,
    pointerAngleDeg: null,
  });
  capturePointerSafely(viewport, event.pointerId);
}

function handleRadialPointerMove(
  event: PointerEvent,
  deps: RadialListenerDeps,
): void {
  const gesture = deps.gestureRef.current;
  if (!gesture || event.pointerId !== gesture.pointerId) return;
  event.preventDefault();
  event.stopPropagation();
  const nextDirection = resolveRadialDirection(
    gesture.centerX,
    gesture.centerY,
    event.clientX,
    event.clientY,
  );
  const pointerAngleDeg = resolveRadialPointerAngleDeg(
    gesture.centerX,
    gesture.centerY,
    event.clientX,
    event.clientY,
  );
  gesture.activeDirection = nextDirection;
  deps.setSession({
    centerX: gesture.centerX,
    centerY: gesture.centerY,
    activeDirection: nextDirection,
    pointerAngleDeg,
  });
}

function handleRadialPointerUp(
  event: PointerEvent,
  deps: RadialListenerDeps,
): void {
  const gesture = deps.gestureRef.current;
  if (!gesture || event.pointerId !== gesture.pointerId) return;
  event.preventDefault();
  event.stopPropagation();
  deps.suppressContextUntilRef.current = Date.now() + CONTEXT_MENU_SUPPRESS_MS;
  const finalDirection = resolveRadialDirection(
    gesture.centerX,
    gesture.centerY,
    event.clientX,
    event.clientY,
  );
  closeRadialGesture(deps.gestureRef, deps.viewport, deps.setSession);
  if (!finalDirection) return;
  const item = deps.itemsRef.current.find(
    (candidate) => candidate.direction === finalDirection,
  );
  if (item && !item.disabled) {
    item.onSelect();
  }
}

function closeRadialGesture(
  gestureRef: RefObject<ActiveRadialGesture | null>,
  viewport: HTMLElement | null,
  setSession: (next: RadialMenuSession | null) => void,
): void {
  const current = gestureRef.current;
  if (!current) return;
  gestureRef.current = null;
  releasePointerCaptureSafely(viewport, current.pointerId);
  setSession(null);
}

function isPlainRightClick(event: MouseEvent): boolean {
  return (
    event.button === 2 &&
    !event.altKey &&
    !event.ctrlKey &&
    !event.metaKey &&
    !event.shiftKey
  );
}

function isTextInputTarget(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false;
  return Boolean(
    target.closest('input, textarea, select, [contenteditable="true"]'),
  );
}
