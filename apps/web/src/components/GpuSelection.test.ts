import { describe, expect, it } from "vitest";

import { parseGpuInput } from "./GpuSelection";

describe("GPU indices typed by hand", () => {
  it("reads comma- or space-separated indices once each", () => {
    expect(parseGpuInput("0,1")).toEqual([0, 1]);
    expect(parseGpuInput(" 2 0, 2 ")).toEqual([2, 0]);
  });

  it("explains an empty choice", () => {
    expect(parseGpuInput("")).toBe("Choose at least one GPU.");
    expect(parseGpuInput(" , ")).toBe("Choose at least one GPU.");
  });

  it("rejects every index that is not a whole number of 0 or more", () => {
    expect(parseGpuInput("0,x,-1,1.5")).toBe(
      'GPU indices must be whole numbers of 0 or more, separated by commas: "x", "-1", "1.5".',
    );
  });
});
