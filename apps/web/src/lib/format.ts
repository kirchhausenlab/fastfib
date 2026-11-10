/** A duration as "m:ss", or "h:mm:ss" from one hour. */
export function formatDurationMs(totalMs: number): string {
  const totalSeconds = Math.floor(Math.max(0, totalMs) / 1000);
  const seconds = totalSeconds % 60;
  const totalMinutes = Math.floor(totalSeconds / 60);
  const minutes = totalMinutes % 60;
  const hours = Math.floor(totalMinutes / 60);
  const pad2 = (value: number) => String(value).padStart(2, "0");
  return hours > 0 ? `${hours}:${pad2(minutes)}:${pad2(seconds)}` : `${minutes}:${pad2(seconds)}`;
}

/** An XYZ shape as "[x, y, z]". */
export function formatXyz(shape: [number, number, number] | null | undefined): string {
  return shape ? `[${shape[0]}, ${shape[1]}, ${shape[2]}]` : "Unknown";
}

/** ``value`` rounded and clamped to [min, max]; ``min`` when it is not finite. */
export function clampInt(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, Math.round(value)));
}
