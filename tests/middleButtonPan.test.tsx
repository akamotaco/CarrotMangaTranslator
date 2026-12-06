// @vitest-environment jsdom
import React, { useRef } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render } from "@testing-library/react";
import { useMiddleButtonPan } from "../src/renderer/src/hooks/useMiddleButtonPan";

function PanViewportHarness({
  enabled = true,
  onChildPointerDown,
}: {
  enabled?: boolean;
  onChildPointerDown?: () => void;
}): React.JSX.Element {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  useMiddleButtonPan(viewportRef, { enabled });
  return (
    <div ref={viewportRef} data-testid="viewport" tabIndex={0}>
      <div
        data-testid="child"
        onPointerDown={() => {
          onChildPointerDown?.();
        }}
      >
        <input data-testid="text-input" />
      </div>
    </div>
  );
}

function makePointerEvent(
  type: string,
  init: {
    button?: number;
    clientX?: number;
    clientY?: number;
    pointerId?: number;
    ctrlKey?: boolean;
  } = {},
): Event {
  const event = new MouseEvent(type, {
    bubbles: true,
    cancelable: true,
    button: init.button ?? 0,
    clientX: init.clientX ?? 0,
    clientY: init.clientY ?? 0,
    ctrlKey: init.ctrlKey ?? false,
  });
  Object.defineProperty(event, "pointerId", {
    value: init.pointerId ?? 1,
  });
  return event;
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("useMiddleButtonPan", () => {
  it("prevents browser autoscroll and grab-pans the viewport without triggering child pointer handlers", () => {
    const rafQueue: FrameRequestCallback[] = [];
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});

    const onChildPointerDown = vi.fn();
    const { getByTestId } = render(
      <PanViewportHarness onChildPointerDown={onChildPointerDown} />,
    );
    const viewport = getByTestId("viewport");
    const child = getByTestId("child");
    viewport.scrollLeft = 200;
    viewport.scrollTop = 150;

    const mouseDown = new MouseEvent("mousedown", {
      bubbles: true,
      cancelable: true,
      button: 1,
    });
    child.dispatchEvent(mouseDown);
    expect(mouseDown.defaultPrevented).toBe(true);

    const auxClick = new MouseEvent("auxclick", {
      bubbles: true,
      cancelable: true,
      button: 1,
    });
    child.dispatchEvent(auxClick);
    expect(auxClick.defaultPrevented).toBe(true);

    child.dispatchEvent(
      makePointerEvent("pointerdown", {
        button: 1,
        clientX: 100,
        clientY: 120,
        pointerId: 7,
      }),
    );
    expect(onChildPointerDown).not.toHaveBeenCalled();
    expect(viewport.dataset.middlePanning).toBe("true");

    window.dispatchEvent(
      makePointerEvent("pointermove", {
        button: 1,
        clientX: 60,
        clientY: 90,
        pointerId: 7,
      }),
    );
    expect(rafQueue).toHaveLength(1);
    rafQueue.shift()?.(16);
    expect(viewport.scrollLeft).toBe(240);
    expect(viewport.scrollTop).toBe(180);

    window.dispatchEvent(
      makePointerEvent("pointerup", {
        button: 1,
        clientX: 50,
        clientY: 70,
        pointerId: 7,
      }),
    );
    expect(viewport.scrollLeft).toBe(250);
    expect(viewport.scrollTop).toBe(200);
    expect(viewport.dataset.middlePanning).toBeUndefined();
  });

  it("does not intercept left clicks, ctrl+middle, or text inputs", () => {
    const onChildPointerDown = vi.fn();
    const { getByTestId } = render(
      <PanViewportHarness onChildPointerDown={onChildPointerDown} />,
    );
    const viewport = getByTestId("viewport");
    const child = getByTestId("child");
    const input = getByTestId("text-input");

    child.dispatchEvent(
      makePointerEvent("pointerdown", { button: 0, clientX: 10, clientY: 10 }),
    );
    expect(onChildPointerDown).toHaveBeenCalledTimes(1);
    expect(viewport.dataset.middlePanning).toBeUndefined();

    child.dispatchEvent(
      makePointerEvent("pointerdown", {
        button: 1,
        ctrlKey: true,
        clientX: 10,
        clientY: 10,
      }),
    );
    expect(onChildPointerDown).toHaveBeenCalledTimes(2);
    expect(viewport.dataset.middlePanning).toBeUndefined();

    input.dispatchEvent(
      makePointerEvent("pointerdown", { button: 1, clientX: 10, clientY: 10 }),
    );
    expect(viewport.dataset.middlePanning).toBeUndefined();
  });

  it("clears grabbing state when disabled or on window blur", () => {
    const { getByTestId, rerender } = render(<PanViewportHarness />);
    const viewport = getByTestId("viewport");
    viewport.dispatchEvent(
      makePointerEvent("pointerdown", { button: 1, clientX: 10, clientY: 10 }),
    );
    expect(viewport.dataset.middlePanning).toBe("true");

    window.dispatchEvent(new Event("blur"));
    expect(viewport.dataset.middlePanning).toBeUndefined();

    viewport.dispatchEvent(
      makePointerEvent("pointerdown", { button: 1, clientX: 10, clientY: 10 }),
    );
    expect(viewport.dataset.middlePanning).toBe("true");

    rerender(<PanViewportHarness enabled={false} />);
    expect(viewport.dataset.middlePanning).toBeUndefined();
  });
});
