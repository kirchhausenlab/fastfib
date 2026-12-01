import { request, requestJson } from "./http";
import type { DatasetValidationItem } from "./preprocess";

export type AlignWith = "both" | "primary" | "secondary";
export type AlignSettingValue = number | number[];
type AlignOptions = {
  xyNm: number;
  zNm: number | null;
  fineFit: boolean;
  even: boolean;
  compress: boolean;
  outputBits: "keep" | 8 | 16;
  windowQuantiles: [number, number];
  alignWith: AlignWith;
  deformations: boolean;
  multiSeparation: boolean;
  bandCorrection: boolean;
  removeLean: boolean;
  keepClipped: boolean;
  gpuIndices: number[] | null;
  settings: Record<string, AlignSettingValue>;
};
export type AlignSetting = {
  name: string;
  kind: "int" | "float" | "ints";
  default: AlignSettingValue;
  description: string;
};

export type AlignDatasetPairInput = {
  primaryDir: string;
  secondaryDir?: string;
};

export type AlignValidationPair = {
  index: number;
  valid: boolean;
  reasons: string[];
  tifCountExpected: number | null;
  xyzShapeExpected?: [number, number, number] | null;
  primary: DatasetValidationItem | null;
  secondary: DatasetValidationItem | null;
  datasets: DatasetValidationItem[];
};

export type ValidateAlignDatasetsResponse = {
  valid: boolean;
  reasons: string[];
  pairs: AlignValidationPair[];
  fsRoots?: string[];
  fsRootsInvalid?: string[];
};

export type AlignConflict = { outputDir: string; outputName: string; kind?: string };

export async function validateAlignDatasets(
  pairs: AlignDatasetPairInput[],
  options?: { signal?: AbortSignal },
): Promise<ValidateAlignDatasetsResponse> {
  return requestJson<ValidateAlignDatasetsResponse>("/api/align/validate-datasets", "Validate Align datasets failed", {
    body: {
      pairs: pairs.map((pair) => ({
        primary_dir: pair.primaryDir,
        secondary_dir: pair.secondaryDir,
      })),
    },
    signal: options?.signal,
  });
}

export async function startAlignJob(payload: {
  saveDir: string;
  pairs: Array<{
    primaryDir: string;
    secondaryDir?: string;
    primaryOutputName?: string;
    secondaryOutputName?: string;
  }>;
  options: AlignOptions;
  overwrite: boolean;
}): Promise<string[]> {
  const resp = await request("/api/jobs/align/start?queue=true", "Start Align failed", {
    conflicts: true,
    body: {
      save_dir: payload.saveDir,
      pairs: payload.pairs.map((pair) => ({
        primary_dir: pair.primaryDir,
        secondary_dir: pair.secondaryDir,
        primary_output_name: pair.primaryOutputName ?? null,
        secondary_output_name: pair.secondaryOutputName ?? null,
      })),
      options: {
        xy_nm: payload.options.xyNm,
        z_nm: payload.options.zNm,
        fine_fit: payload.options.fineFit,
        even: payload.options.even,
        compress: payload.options.compress,
        output_bits: payload.options.outputBits,
        window_quantiles: payload.options.windowQuantiles,
        align_with: payload.options.alignWith,
        deformations: payload.options.deformations,
        multi_separation: payload.options.multiSeparation,
        band_correction: payload.options.bandCorrection,
        remove_lean: payload.options.removeLean,
        keep_clipped: payload.options.keepClipped,
        gpu_indices: payload.options.gpuIndices,
        settings: payload.options.settings,
      },
      overwrite: payload.overwrite,
    },
  });
  const { jobIds } = (await resp.json()) as { jobIds?: unknown };
  if (!Array.isArray(jobIds) || jobIds.length === 0 || !jobIds.every((jobId) => typeof jobId === "string")) {
    throw new Error("Start Align failed: invalid response.");
  }
  return jobIds as string[];
}

export async function fetchAlignSettings(options?: { signal?: AbortSignal }): Promise<AlignSetting[]> {
  const data = await requestJson<{ settings: AlignSetting[] }>("/api/align/settings", "Alignment settings failed", {
    signal: options?.signal,
  });
  return data.settings;
}
