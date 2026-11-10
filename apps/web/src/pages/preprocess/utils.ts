import type { Bbox2d } from "../../components/PreprocessCropWidget";

export function computeRangeBbox(
  z0: number,
  z1: number,
  xMin: Float64Array,
  xMax: Float64Array,
  yMin: Float64Array,
  yMax: Float64Array,
  mode: "union" | "intersection",
): Bbox2d | null {
  const start = Math.max(0, Math.floor(z0));
  const end = Math.min(xMin.length, Math.floor(z1));
  if (end <= start) return null;

  let foundAny = false;
  let bx0 = mode === "union" ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY;
  let by0 = mode === "union" ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY;
  let bx1 = mode === "union" ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
  let by1 = mode === "union" ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;

  for (let zi = start; zi < end; zi += 1) {
    const x0 = xMin[zi];
    const x1 = xMax[zi];
    const y0 = yMin[zi];
    const y1 = yMax[zi];
    const valid = Number.isFinite(x0) && Number.isFinite(x1) && Number.isFinite(y0) && Number.isFinite(y1);

    if (!valid) {
      if (mode === "intersection") return null;
      continue;
    }
    foundAny = true;

    if (mode === "union") {
      if (x0 < bx0) bx0 = x0;
      if (y0 < by0) by0 = y0;
      if (x1 > bx1) bx1 = x1;
      if (y1 > by1) by1 = y1;
    } else {
      if (x0 > bx0) bx0 = x0;
      if (y0 > by0) by0 = y0;
      if (x1 < bx1) bx1 = x1;
      if (y1 < by1) by1 = y1;
    }
  }

  if (!foundAny) return null;
  if (!(bx0 < bx1 && by0 < by1)) return null;
  return { x0: Math.round(bx0), y0: Math.round(by0), x1: Math.round(bx1), y1: Math.round(by1) };
}
