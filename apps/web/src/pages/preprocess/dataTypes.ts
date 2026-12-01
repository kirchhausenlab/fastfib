import type { MaskCval } from "../../api/preprocess";

export type OutputBits = 8 | 16;

const INTEGER_RANGE: Record<string, [number, number]> = {
  uint8: [0, 255],
  int8: [-128, 127],
  uint16: [0, 65535],
  int16: [-32768, 32767],
};

export function inputBits(dtype: string | null | undefined): OutputBits | null {
  if (dtype === "uint8" || dtype === "int8") return 8;
  if (dtype === "uint16" || dtype === "int16") return 16;
  return null;
}

export function defaultOutputBits(dtype: string | null | undefined): OutputBits {
  return inputBits(dtype) ?? 16;
}

export function needsWindow(dtype: string | null | undefined, bits: OutputBits): boolean {
  const source = inputBits(dtype);
  return source === null || (source === 16 && bits === 8);
}

export function maskValue(bits: OutputBits): number {
  return bits === 8 ? 255 : 65535;
}

export function bitDepthChoices(dtype: string | null | undefined): {
  intro: string;
  options: Array<{ value: "8" | "16"; label: string }>;
} {
  const bits = inputBits(dtype);
  if (bits === 8)
    return {
      intro: `Your data is 8-bit (${dtype}).`,
      options: [
        { value: "8", label: "Remain in 8-bit" },
        { value: "16", label: "Convert to 16-bit" },
      ],
    };
  if (bits === 16)
    return {
      intro: `Your data is 16-bit (${dtype}).`,
      options: [
        { value: "8", label: "Convert to 8-bit" },
        { value: "16", label: "Remain in 16-bit" },
      ],
    };
  return {
    intro: `Your data is 32-bit (${dtype ?? "float32"}).`,
    options: [
      { value: "8", label: "Convert to 8-bit" },
      { value: "16", label: "Convert to 16-bit" },
    ],
  };
}

export function parseMaskCval(input: string, noMask: boolean, dtype: string | null | undefined): MaskCval | undefined {
  if (noMask) return null;
  const text = input.trim();
  const range = dtype ? INTEGER_RANGE[dtype] : undefined;
  if (!range && text.toLowerCase() === "nan") return "NaN";
  if (text === "") return undefined;
  const value = Number(text);
  if (!Number.isFinite(value)) return undefined;
  if (range && (!Number.isInteger(value) || value < range[0] || value > range[1])) return undefined;
  return value;
}

export function maskCvalProblem(input: string, noMask: boolean, dtype: string | null | undefined): string | null {
  if (parseMaskCval(input, noMask, dtype) !== undefined) return null;
  const range = dtype ? INTEGER_RANGE[dtype] : undefined;
  return range
    ? `Mask cval must be a whole number from ${range[0]} to ${range[1]} for ${dtype} data.`
    : "Mask cval must be a number or NaN.";
}

export function prefilledMaskCval(firstPixel: number | null | undefined, dtype: string | null | undefined): string {
  const range = dtype ? INTEGER_RANGE[dtype] : undefined;
  if (!range) return "NaN";
  if (firstPixel === 0 || firstPixel === range[1]) return String(firstPixel);
  return "0";
}
