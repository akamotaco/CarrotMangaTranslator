export const RADIAL_DIRECTIONS = [
  "n",
  "ne",
  "e",
  "se",
  "s",
  "sw",
  "w",
  "nw",
] as const;

export type RadialDirection = (typeof RADIAL_DIRECTIONS)[number];

export const RADIAL_MENU_SIZE_PX = 292;
export const RADIAL_MENU_CENTER_PX = RADIAL_MENU_SIZE_PX / 2;
export const RADIAL_MENU_RADIUS_OUTER = 140;
export const RADIAL_MENU_RADIUS_INNER = 44;
export const RADIAL_MENU_LABEL_RADIUS = 95;
export const RADIAL_MENU_DEADZONE_PX = 28;
const RADIAL_MENU_VIEWPORT_MARGIN_PX = 12;
const SECTOR_ANGLE_DEG = 45;
const SECTOR_GAP_DEG = 1.6;

export function clampRadialMenuCenter(
  clientX: number,
  clientY: number,
  viewportWidth: number,
  viewportHeight: number,
  outerRadius = RADIAL_MENU_RADIUS_OUTER,
): { x: number; y: number } {
  const pad = outerRadius + RADIAL_MENU_VIEWPORT_MARGIN_PX;
  const maxX = Math.max(pad, viewportWidth - pad);
  const maxY = Math.max(pad, viewportHeight - pad);
  return {
    x: Math.min(maxX, Math.max(pad, clientX)),
    y: Math.min(maxY, Math.max(pad, clientY)),
  };
}

export function resolveRadialDirection(
  centerX: number,
  centerY: number,
  pointerX: number,
  pointerY: number,
  deadzonePx = RADIAL_MENU_DEADZONE_PX,
): RadialDirection | null {
  const dx = pointerX - centerX;
  const dy = pointerY - centerY;
  if (Math.hypot(dx, dy) < deadzonePx) return null;
  const angleDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
  const shifted = (((angleDeg + 90 + SECTOR_ANGLE_DEG / 2) % 360) + 360) % 360;
  const index = Math.floor(shifted / SECTOR_ANGLE_DEG) % RADIAL_DIRECTIONS.length;
  return RADIAL_DIRECTIONS[index] ?? null;
}

export function resolveRadialPointerAngleDeg(
  centerX: number,
  centerY: number,
  pointerX: number,
  pointerY: number,
  deadzonePx = RADIAL_MENU_DEADZONE_PX,
): number | null {
  const dx = pointerX - centerX;
  const dy = pointerY - centerY;
  if (Math.hypot(dx, dy) < deadzonePx) return null;
  return (Math.atan2(dy, dx) * 180) / Math.PI;
}

export function radialDirectionIndex(direction: RadialDirection): number {
  return RADIAL_DIRECTIONS.indexOf(direction);
}

export function buildRadialWedgePath(
  index: number,
  innerRadius = RADIAL_MENU_RADIUS_INNER,
  outerRadius = RADIAL_MENU_RADIUS_OUTER,
  center = RADIAL_MENU_CENTER_PX,
): string {
  const { startRad, endRad } = resolveSectorRadians(index);
  const outerStart = polarPoint(center, outerRadius, startRad);
  const outerEnd = polarPoint(center, outerRadius, endRad);
  const innerEnd = polarPoint(center, innerRadius, endRad);
  const innerStart = polarPoint(center, innerRadius, startRad);
  return [
    `M ${outerStart.x} ${outerStart.y}`,
    `A ${outerRadius} ${outerRadius} 0 0 1 ${outerEnd.x} ${outerEnd.y}`,
    `L ${innerEnd.x} ${innerEnd.y}`,
    `A ${innerRadius} ${innerRadius} 0 0 0 ${innerStart.x} ${innerStart.y}`,
    "Z",
  ].join(" ");
}

export function buildRadialAccentArcPath(
  index: number,
  radius = RADIAL_MENU_RADIUS_OUTER - 1.5,
  center = RADIAL_MENU_CENTER_PX,
): string {
  const { startRad, endRad } = resolveSectorRadians(index);
  const start = polarPoint(center, radius, startRad);
  const end = polarPoint(center, radius, endRad);
  return `M ${start.x} ${start.y} A ${radius} ${radius} 0 0 1 ${end.x} ${end.y}`;
}

export function resolveRadialLabelPoint(
  index: number,
  radius = RADIAL_MENU_LABEL_RADIUS,
  center = RADIAL_MENU_CENTER_PX,
): { x: number; y: number } {
  const centerAngleRad = ((-90 + index * SECTOR_ANGLE_DEG) * Math.PI) / 180;
  return polarPoint(center, radius, centerAngleRad);
}

function resolveSectorRadians(index: number): {
  startRad: number;
  endRad: number;
} {
  const centerAngleDeg = -90 + index * SECTOR_ANGLE_DEG;
  const halfSpan = SECTOR_ANGLE_DEG / 2 - SECTOR_GAP_DEG / 2;
  return {
    startRad: ((centerAngleDeg - halfSpan) * Math.PI) / 180,
    endRad: ((centerAngleDeg + halfSpan) * Math.PI) / 180,
  };
}

function polarPoint(
  center: number,
  radius: number,
  angleRad: number,
): { x: number; y: number } {
  return {
    x: roundCoord(center + radius * Math.cos(angleRad)),
    y: roundCoord(center + radius * Math.sin(angleRad)),
  };
}

function roundCoord(value: number): number {
  return Math.round(value * 100) / 100;
}
