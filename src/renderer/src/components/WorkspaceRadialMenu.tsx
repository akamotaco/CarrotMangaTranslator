import React from "react";
import { createPortal } from "react-dom";
import { useTranslation } from "react-i18next";
import {
  DEFAULT_WHEEL_ZOOM_SENSITIVITY_PERCENT,
  type WheelZoomSensitivityPercent,
} from "../../../shared/settingsTypes";
import {
  buildRadialAccentArcPath,
  buildRadialWedgePath,
  RADIAL_MENU_CENTER_PX,
  RADIAL_MENU_RADIUS_INNER,
  RADIAL_MENU_RADIUS_OUTER,
  RADIAL_MENU_SIZE_PX,
  radialDirectionIndex,
  resolveRadialLabelPoint,
  type RadialDirection,
} from "../lib/radialMenuGeometry";
import {
  useWorkspaceRadialMenu,
  type RadialMenuSession,
} from "../hooks/useWorkspaceRadialMenu";
import {
  useWorkspaceRadialSlots,
  type RadialSlotSpec,
  type UseWorkspaceRadialSlotsInput,
} from "./workspaceRadialSlots";
import styles from "./WorkspaceRadialMenu.module.css";

export type WorkspaceRadialMenuProps = UseWorkspaceRadialSlotsInput & {
  effectiveScale: number | null;
  enabled: boolean;
  previewSession?: RadialMenuSession | null;
  workspacePanelRef: React.RefObject<HTMLElement | null>;
};

export function WorkspaceRadialMenu(
  props: WorkspaceRadialMenuProps,
): React.JSX.Element | null {
  const slots = useWorkspaceRadialSlots(props);
  const liveSession = useWorkspaceRadialMenu({
    enabled: props.enabled,
    items: slots,
    viewportRef: props.workspacePanelRef,
  });
  const session = props.previewSession ?? liveSession;
  if (!session || typeof document === "undefined") return null;

  const zoomPercent = Math.round(
    (props.effectiveScale ?? props.workspaceZoom) * 100,
  );
  const wheelZoomSensitivityPercent =
    props.wheelZoomSensitivityPercent ?? DEFAULT_WHEEL_ZOOM_SENSITIVITY_PERCENT;
  return createPortal(
    <WorkspaceRadialMenuOverlay
      session={session}
      slots={slots}
      wheelZoomSensitivityPercent={wheelZoomSensitivityPercent}
      zoomPercent={zoomPercent}
    />,
    document.body,
  );
}

function WorkspaceRadialMenuOverlay({
  session,
  slots,
  wheelZoomSensitivityPercent,
  zoomPercent,
}: {
  session: RadialMenuSession;
  slots: readonly RadialSlotSpec[];
  wheelZoomSensitivityPercent: WheelZoomSensitivityPercent;
  zoomPercent: number;
}): React.JSX.Element {
  const { t } = useTranslation("components");
  const activeSlot = resolveActiveSlot(slots, session.activeDirection);
  return (
    <div
      className={styles.overlay}
      role="menu"
      aria-label={t("workspace.view.label")}
      data-workspace-radial-menu="true"
      style={{
        left: `${session.centerX}px`,
        top: `${session.centerY}px`,
        width: `${RADIAL_MENU_SIZE_PX}px`,
        height: `${RADIAL_MENU_SIZE_PX}px`,
      }}
    >
      <RadialMenuSvg
        activeSlot={activeSlot}
        pointerAngleDeg={session.pointerAngleDeg}
        slots={slots}
      />
      <div className={styles.itemOverlay}>
        {slots.map((slot) => (
          <RadialSlotItem
            key={slot.direction}
            active={activeSlot?.direction === slot.direction}
            slot={slot}
          />
        ))}
        <RadialHub
          activeSlot={activeSlot}
          wheelZoomSensitivityPercent={wheelZoomSensitivityPercent}
          zoomPercent={zoomPercent}
        />
      </div>
    </div>
  );
}

function RadialMenuSvg({
  activeSlot,
  pointerAngleDeg,
  slots,
}: {
  activeSlot: RadialSlotSpec | null;
  pointerAngleDeg: number | null;
  slots: readonly RadialSlotSpec[];
}): React.JSX.Element {
  const activeIndex = activeSlot
    ? radialDirectionIndex(activeSlot.direction)
    : -1;
  return (
    <svg
      className={styles.svg}
      width={RADIAL_MENU_SIZE_PX}
      height={RADIAL_MENU_SIZE_PX}
      viewBox={`0 0 ${RADIAL_MENU_SIZE_PX} ${RADIAL_MENU_SIZE_PX}`}
      aria-hidden="true"
    >
      <circle
        className={styles.backdropRing}
        cx={RADIAL_MENU_CENTER_PX}
        cy={RADIAL_MENU_CENTER_PX}
        r={RADIAL_MENU_RADIUS_OUTER + 2}
      />
      {slots.map((slot, index) => (
        <path
          key={slot.direction}
          className={styles.wedge}
          d={buildRadialWedgePath(index)}
          data-active={activeSlot?.direction === slot.direction}
          data-current={slot.current === true}
          data-disabled={slot.disabled === true}
        />
      ))}
      {activeIndex >= 0 ? (
        <path
          className={styles.accentArc}
          d={buildRadialAccentArcPath(activeIndex)}
        />
      ) : null}
      <circle
        className={styles.hubBg}
        cx={RADIAL_MENU_CENTER_PX}
        cy={RADIAL_MENU_CENTER_PX}
        r={RADIAL_MENU_RADIUS_INNER - 4}
        data-has-active={Boolean(activeSlot)}
      />
      {pointerAngleDeg !== null ? (
        <RadialHubIndicator angleDeg={pointerAngleDeg} />
      ) : null}
    </svg>
  );
}

function RadialHubIndicator({
  angleDeg,
}: {
  angleDeg: number;
}): React.JSX.Element {
  const rad = (angleDeg * Math.PI) / 180;
  const tipRadius = RADIAL_MENU_RADIUS_INNER - 1;
  const cx = RADIAL_MENU_CENTER_PX + tipRadius * Math.cos(rad);
  const cy = RADIAL_MENU_CENTER_PX + tipRadius * Math.sin(rad);
  return <circle className={styles.hubPointer} cx={cx} cy={cy} r={3.5} />;
}

function RadialSlotItem({
  active,
  slot,
}: {
  active: boolean;
  slot: RadialSlotSpec;
}): React.JSX.Element {
  const index = radialDirectionIndex(slot.direction);
  const point = resolveRadialLabelPoint(index);
  return (
    <div
      className={styles.item}
      role="menuitem"
      aria-label={slot.label}
      aria-disabled={slot.disabled === true}
      data-radial-direction={slot.direction}
      data-active={active}
      data-current={slot.current === true}
      data-disabled={slot.disabled === true}
      style={{ left: `${point.x}px`, top: `${point.y}px` }}
    >
      <span className={styles.icon}>{slot.icon}</span>
      <span className={styles.label}>{slot.shortLabel ?? slot.label}</span>
      {slot.current ? <span className={styles.currentDot} /> : null}
    </div>
  );
}

function RadialHub({
  activeSlot,
  wheelZoomSensitivityPercent,
  zoomPercent,
}: {
  activeSlot: RadialSlotSpec | null;
  wheelZoomSensitivityPercent: WheelZoomSensitivityPercent;
  zoomPercent: number;
}): React.JSX.Element {
  return (
    <div className={styles.hub} data-has-active={Boolean(activeSlot)}>
      {activeSlot ? (
        <>
          <span className={styles.icon}>{activeSlot.icon}</span>
          <span className={styles.hubTitle}>
            {activeSlot.shortLabel ?? activeSlot.label}
          </span>
          {activeSlot.detail ? (
            <span className={styles.hubSub}>{activeSlot.detail}</span>
          ) : null}
        </>
      ) : (
        <>
          <span className={styles.hubTitle}>{zoomPercent}%</span>
          <span className={styles.hubSub}>±{wheelZoomSensitivityPercent}%</span>
        </>
      )}
    </div>
  );
}

function resolveActiveSlot(
  slots: readonly RadialSlotSpec[],
  direction: RadialDirection | null,
): RadialSlotSpec | null {
  if (!direction) return null;
  const slot = slots.find((candidate) => candidate.direction === direction);
  return slot && !slot.disabled ? slot : null;
}
