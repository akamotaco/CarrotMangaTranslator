// @vitest-environment jsdom
import React, { useRef } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, act } from "@testing-library/react";
import {
  clampRadialMenuCenter,
  resolveRadialDirection,
} from "../src/renderer/src/lib/radialMenuGeometry";
import { WorkspaceRadialMenu } from "../src/renderer/src/components/WorkspaceRadialMenu";
import type { WorkspaceFitMode } from "../src/renderer/src/lib/workspaceZoom";

function makePointerEvent(
  type: string,
  init: {
    button?: number;
    clientX?: number;
    clientY?: number;
    pointerId?: number;
    altKey?: boolean;
  } = {},
): Event {
  const event = new MouseEvent(type, {
    bubbles: true,
    cancelable: true,
    button: init.button ?? 0,
    clientX: init.clientX ?? 0,
    clientY: init.clientY ?? 0,
    altKey: init.altKey ?? false,
  });
  Object.defineProperty(event, "pointerId", {
    value: init.pointerId ?? 1,
  });
  return event;
}

type HarnessProps = {
  canSelectPreviousPage?: boolean;
  canSelectNextPage?: boolean;
  fitMode?: WorkspaceFitMode;
  wheelZoomSensitivityPercent?: number;
  workspaceZoom?: number;
  onChangeFitMode?: (mode: WorkspaceFitMode) => void;
  onChangeWheelZoomSensitivityPercent?: (value: number) => void;
  onSelectPreviousPage?: () => void;
  onSelectNextPage?: () => void;
};

function RadialHarness({
  canSelectPreviousPage = true,
  canSelectNextPage = true,
  fitMode = "contain",
  wheelZoomSensitivityPercent = 20,
  workspaceZoom = 1,
  onChangeFitMode = vi.fn(),
  onChangeWheelZoomSensitivityPercent = vi.fn(),
  onSelectPreviousPage = vi.fn(),
  onSelectNextPage = vi.fn(),
}: HarnessProps): React.JSX.Element {
  const panelRef = useRef<HTMLDivElement | null>(null);
  return (
    <div ref={panelRef} data-testid="workspace" tabIndex={0}>
      <WorkspaceRadialMenu
        canSelectNextPage={canSelectNextPage}
        canSelectPreviousPage={canSelectPreviousPage}
        effectiveScale={1}
        enabled
        fitMode={fitMode}
        onChangeFitMode={onChangeFitMode}
        onChangeWheelZoomSensitivityPercent={
          onChangeWheelZoomSensitivityPercent
        }
        onSelectNextPage={onSelectNextPage}
        onSelectPreviousPage={onSelectPreviousPage}
        wheelZoomSensitivityPercent={wheelZoomSensitivityPercent}
        workspacePanelRef={panelRef}
        workspaceZoom={workspaceZoom}
      />
    </div>
  );
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("radialMenuGeometry", () => {
  it("resolves all 8 compass sectors and respects the center deadzone", () => {
    expect(resolveRadialDirection(400, 400, 410, 410)).toBeNull();
    expect(resolveRadialDirection(400, 400, 400, 320)).toBe("n");
    expect(resolveRadialDirection(400, 400, 460, 340)).toBe("ne");
    expect(resolveRadialDirection(400, 400, 490, 400)).toBe("e");
    expect(resolveRadialDirection(400, 400, 460, 460)).toBe("se");
    expect(resolveRadialDirection(400, 400, 400, 490)).toBe("s");
    expect(resolveRadialDirection(400, 400, 340, 460)).toBe("sw");
    expect(resolveRadialDirection(400, 400, 310, 400)).toBe("w");
    expect(resolveRadialDirection(400, 400, 340, 340)).toBe("nw");
  });

  it("clamps center coordinates inside viewport edges", () => {
    expect(clampRadialMenuCenter(10, 10, 1280, 720, 140)).toEqual({
      x: 152,
      y: 152,
    });
    expect(clampRadialMenuCenter(1270, 710, 1280, 720, 140)).toEqual({
      x: 1128,
      y: 568,
    });
  });
});

describe("WorkspaceRadialMenu", () => {
  it("opens on right-click hold, executes all 8 directional actions on release, and suppresses contextmenu", () => {
    Object.defineProperty(window, "innerWidth", {
      value: 1400,
      configurable: true,
    });
    Object.defineProperty(window, "innerHeight", {
      value: 900,
      configurable: true,
    });
    const onSelectPreviousPage = vi.fn();
    const onSelectNextPage = vi.fn();
    const onChangeWheelZoomSensitivityPercent = vi.fn();
    const onChangeFitMode = vi.fn();
    const { getByTestId } = render(
      <RadialHarness
        onChangeFitMode={onChangeFitMode}
        onChangeWheelZoomSensitivityPercent={
          onChangeWheelZoomSensitivityPercent
        }
        onSelectNextPage={onSelectNextPage}
        onSelectPreviousPage={onSelectPreviousPage}
        wheelZoomSensitivityPercent={20}
      />,
    );
    const workspace = getByTestId("workspace");

    const dragAndRelease = (dx: number, dy: number) => {
      act(() => {
        workspace.dispatchEvent(
          makePointerEvent("pointerdown", {
            button: 2,
            clientX: 500,
            clientY: 450,
            pointerId: 5,
          }),
        );
      });
      expect(
        document.querySelector('[data-workspace-radial-menu="true"]'),
      ).not.toBeNull();
      act(() => {
        window.dispatchEvent(
          makePointerEvent("pointermove", {
            button: 2,
            clientX: 500 + dx,
            clientY: 450 + dy,
            pointerId: 5,
          }),
        );
      });
      act(() => {
        window.dispatchEvent(
          makePointerEvent("pointerup", {
            button: 2,
            clientX: 500 + dx,
            clientY: 450 + dy,
            pointerId: 5,
          }),
        );
      });
      expect(
        document.querySelector('[data-workspace-radial-menu="true"]'),
      ).toBeNull();
    };

    dragAndRelease(0, -90);
    expect(onSelectPreviousPage).toHaveBeenCalledTimes(1);

    dragAndRelease(0, 90);
    expect(onSelectNextPage).toHaveBeenCalledTimes(1);

    dragAndRelease(90, 0);
    expect(onChangeWheelZoomSensitivityPercent).toHaveBeenLastCalledWith(25);

    dragAndRelease(-90, 0);
    expect(onChangeWheelZoomSensitivityPercent).toHaveBeenLastCalledWith(15);

    dragAndRelease(-70, -70);
    expect(onChangeFitMode).toHaveBeenLastCalledWith("contain");

    dragAndRelease(70, -70);
    expect(onChangeFitMode).toHaveBeenLastCalledWith("actual");

    dragAndRelease(-70, 70);
    expect(onChangeFitMode).toHaveBeenLastCalledWith("width");

    dragAndRelease(70, 70);
    expect(onChangeFitMode).toHaveBeenLastCalledWith("height");

    const contextMenu = new MouseEvent("contextmenu", {
      bubbles: true,
      cancelable: true,
      button: 2,
    });
    workspace.dispatchEvent(contextMenu);
    expect(contextMenu.defaultPrevented).toBe(true);
  });

  it("cancels in center deadzone, on Escape, on disabled item, and ignores Alt+RMB", () => {
    Object.defineProperty(window, "innerWidth", {
      value: 1400,
      configurable: true,
    });
    Object.defineProperty(window, "innerHeight", {
      value: 900,
      configurable: true,
    });
    const onSelectPreviousPage = vi.fn();
    const onChangeWheelZoomSensitivityPercent = vi.fn();
    const { getByTestId } = render(
      <RadialHarness
        canSelectPreviousPage={false}
        onChangeWheelZoomSensitivityPercent={
          onChangeWheelZoomSensitivityPercent
        }
        onSelectPreviousPage={onSelectPreviousPage}
      />,
    );
    const workspace = getByTestId("workspace");

    // Alt+RMB must be ignored (reserved for brush radius resize)
    act(() => {
      workspace.dispatchEvent(
        makePointerEvent("pointerdown", {
          button: 2,
          altKey: true,
          clientX: 500,
          clientY: 450,
          pointerId: 1,
        }),
      );
    });
    expect(
      document.querySelector('[data-workspace-radial-menu="true"]'),
    ).toBeNull();

    // Deadzone release cancels
    act(() => {
      workspace.dispatchEvent(
        makePointerEvent("pointerdown", {
          button: 2,
          clientX: 500,
          clientY: 450,
          pointerId: 2,
        }),
      );
      window.dispatchEvent(
        makePointerEvent("pointerup", {
          button: 2,
          clientX: 505,
          clientY: 455,
          pointerId: 2,
        }),
      );
    });
    expect(onChangeWheelZoomSensitivityPercent).not.toHaveBeenCalled();

    // Disabled north item does not fire
    act(() => {
      workspace.dispatchEvent(
        makePointerEvent("pointerdown", {
          button: 2,
          clientX: 500,
          clientY: 450,
          pointerId: 3,
        }),
      );
      window.dispatchEvent(
        makePointerEvent("pointerup", {
          button: 2,
          clientX: 500,
          clientY: 340,
          pointerId: 3,
        }),
      );
    });
    expect(onSelectPreviousPage).not.toHaveBeenCalled();

    // Escape closes without firing
    act(() => {
      workspace.dispatchEvent(
        makePointerEvent("pointerdown", {
          button: 2,
          clientX: 500,
          clientY: 450,
          pointerId: 4,
        }),
      );
      window.dispatchEvent(
        makePointerEvent("pointermove", {
          button: 2,
          clientX: 600,
          clientY: 450,
          pointerId: 4,
        }),
      );
      window.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
      window.dispatchEvent(
        makePointerEvent("pointerup", {
          button: 2,
          clientX: 600,
          clientY: 450,
          pointerId: 4,
        }),
      );
    });
    expect(onChangeWheelZoomSensitivityPercent).not.toHaveBeenCalled();
  });

  it("disables wheel zoom ratio adjustments at min (1%) and max (50%) bounds", () => {
    const onChangeWheelZoomSensitivityPercent = vi.fn();
    const { getByTestId, rerender } = render(
      <RadialHarness
        onChangeWheelZoomSensitivityPercent={
          onChangeWheelZoomSensitivityPercent
        }
        wheelZoomSensitivityPercent={1}
      />,
    );
    const workspace = getByTestId("workspace");

    // West (decrease) disabled at 1%
    act(() => {
      workspace.dispatchEvent(
        makePointerEvent("pointerdown", {
          button: 2,
          clientX: 500,
          clientY: 450,
          pointerId: 10,
        }),
      );
      window.dispatchEvent(
        makePointerEvent("pointerup", {
          button: 2,
          clientX: 400,
          clientY: 450,
          pointerId: 10,
        }),
      );
    });
    expect(onChangeWheelZoomSensitivityPercent).not.toHaveBeenCalled();

    // East (increase) disabled at 50%
    rerender(
      <RadialHarness
        onChangeWheelZoomSensitivityPercent={
          onChangeWheelZoomSensitivityPercent
        }
        wheelZoomSensitivityPercent={50}
      />,
    );
    act(() => {
      workspace.dispatchEvent(
        makePointerEvent("pointerdown", {
          button: 2,
          clientX: 500,
          clientY: 450,
          pointerId: 11,
        }),
      );
      window.dispatchEvent(
        makePointerEvent("pointerup", {
          button: 2,
          clientX: 600,
          clientY: 450,
          pointerId: 11,
        }),
      );
    });
    expect(onChangeWheelZoomSensitivityPercent).not.toHaveBeenCalled();
  });
});
