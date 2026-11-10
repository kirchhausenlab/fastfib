/** Per-axis blur values in pixels (deblur strength, sigma_max): Z, Y, X for 3D models and Y, X for 2D. */

export type Dimension = "2d" | "3d";

export function axisNames(dimension: Dimension): string[] {
  return dimension === "3d" ? ["Z", "Y", "X"] : ["Y", "X"];
}

/** Empty fields, one per axis. */
export function emptyAxes(dimension: Dimension): string[] {
  return axisNames(dimension).map(() => "");
}

/**
 * The values typed per axis, or why they cannot be used: each a number of 0 or more, not all 0 (0 is no
 * blur along that axis), and each at most ``limits`` (the model's sigma_max) when given.
 */
export function parseAxes(values: string[], label: string, limits?: number[] | null): number[] | string {
  if (values.some((value) => value.trim() === "")) return `Set the ${label} on every axis.`;
  const parsed = values.map((value) => Number(value.trim()));
  if (parsed.some((value) => !Number.isFinite(value) || value < 0)) return `The ${label} must be 0 or more.`;
  if (!parsed.some((value) => value > 0)) return `The ${label} must be above 0 on at least one axis.`;
  if (limits && parsed.some((value, idx) => value > limits[idx]))
    return `The ${label} must be at most this model's sigma_max (${limits.join(", ")}) on each axis.`;
  return parsed;
}

/** "Z 0, Y 2, X 2 px". */
export function formatAxes(values: number[]): string {
  const names = values.length === 3 ? ["Z", "Y", "X"] : ["Y", "X"];
  return `${values.map((value, idx) => `${names[idx]} ${value}`).join(", ")} px`;
}
