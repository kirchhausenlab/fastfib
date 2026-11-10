import { describe, expect, it } from "vitest";

import {
  bitDepthChoices,
  defaultOutputBits,
  maskCvalProblem,
  needsWindow,
  parseMaskCval,
  prefilledMaskCval,
} from "./dataTypes";

describe("Preprocess data types", () => {
  it("keeps the input's bit depth by default and 16-bit for float data", () => {
    expect(defaultOutputBits("uint8")).toBe(8);
    expect(defaultOutputBits("int16")).toBe(16);
    expect(defaultOutputBits("float32")).toBe(16);
    expect(bitDepthChoices("int8").options.map((option) => option.label)).toEqual([
      "Remain in 8-bit",
      "Convert to 16-bit",
    ]);
    expect(bitDepthChoices("float32").intro).toBe("Your data is 32-bit (float32).");
  });

  it("uses a window only for 16-bit → 8-bit and float data", () => {
    expect(needsWindow("uint8", 16)).toBe(false);
    expect(needsWindow("uint16", 16)).toBe(false);
    expect(needsWindow("uint16", 8)).toBe(true);
    expect(needsWindow("float32", 16)).toBe(true);
  });

  it("accepts only cvals that can occur in the data", () => {
    expect(parseMaskCval("255", false, "uint8")).toBe(255);
    expect(parseMaskCval("anything", true, "uint8")).toBeNull();
    expect(parseMaskCval("256", false, "uint8")).toBeUndefined();
    expect(parseMaskCval("1.5", false, "uint16")).toBeUndefined();
    expect(parseMaskCval("-32768", false, "int16")).toBe(-32768);
    expect(parseMaskCval("nan", false, "float32")).toBe("NaN");
    expect(parseMaskCval("NaN", false, "uint8")).toBeUndefined();
    expect(parseMaskCval("0.25", false, "float32")).toBe(0.25);
    expect(maskCvalProblem("300", false, "uint8")).toBe(
      "Mask cval must be a whole number from 0 to 255 for uint8 data.",
    );
  });

  it("pre-fills the cval from the first pixel only when it is 0 or the type's maximum", () => {
    expect(prefilledMaskCval(255, "uint8")).toBe("255");
    expect(prefilledMaskCval(65535, "uint16")).toBe("65535");
    expect(prefilledMaskCval(37, "uint8")).toBe("0");
    expect(prefilledMaskCval(null, "float32")).toBe("NaN");
  });
});
