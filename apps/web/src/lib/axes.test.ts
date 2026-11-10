import { describe, expect, it } from "vitest";

import { axisNames, emptyAxes, formatAxes, parseAxes } from "./axes";

describe("per-axis blur values", () => {
  it("has one value per axis of the model", () => {
    expect(axisNames("3d")).toEqual(["Z", "Y", "X"]);
    expect(emptyAxes("2d")).toEqual(["", ""]);
  });

  it("accepts anisotropic values within the limits and explains the rest", () => {
    expect(parseAxes(["0", "2", "1.5"], "deblur strength", [2, 2, 2])).toEqual([0, 2, 1.5]);
    expect(parseAxes(["", "2", "2"], "deblur strength")).toBe("Set the deblur strength on every axis.");
    expect(parseAxes(["-1", "2"], "sigma_max")).toBe("The sigma_max must be 0 or more.");
    expect(parseAxes(["0", "0"], "sigma_max")).toBe("The sigma_max must be above 0 on at least one axis.");
    expect(parseAxes(["2", "3", "2"], "deblur strength", [2, 2, 2])).toBe(
      "The deblur strength must be at most this model's sigma_max (2, 2, 2) on each axis.",
    );
    expect(formatAxes([0, 2, 2])).toBe("Z 0, Y 2, X 2 px");
  });
});
