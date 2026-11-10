import { request, requestJson } from "./http";
import type { DatasetValidationItem } from "./preprocess";

/** "both": every detector of the set; one detector takes both roles of the method. */
export type AlignWith = "both" | "primary" | "secondary";
/** An overridable method constant: a number, or a list of integers. */
export type AlignSettingValue = number | number[];
type AlignOptions = {
  /** Square XY pixel size in nm (validated at 1 and 5). */
  xyNm: number;
  /** Z step: nominal thickness of one milling step in nm; null uses the XY pixel size. */
  zNm: number | null;
  /** Refine accepted deformations row by row. */
  fineFit: boolean;
  /** Estimate the depth of every slice and write the stack resampled to evenly spaced depths. */
  even: boolean;
  /** Lossless deflate compression of the output TIFFs. */
  compress: boolean;
  /** "keep" each set's input bit depth, or 8 / 16 for every set. */
  outputBits: "keep" | 8 | 16;
  /** Quantiles of the intensity window of 16-bit input. */
  windowQuantiles: [number, number];
  alignWith: AlignWith;
  deformations: boolean;
  multiSeparation: boolean;
  bandCorrection: boolean;
  removeLean: boolean;
  /** Rigid proposals use clipped pixels instead of treating them like padding. */
  keepClipped: boolean;
  /** null: every GPU the server sees. */
  gpuIndices: number[] | null;
  /** Overridden method constants by name. */
  settings: Record<string, AlignSettingValue>;
};
export type AlignSetting = {
  name: string;
  kind: "int" | "float" | "ints";
  /** The value the method was validated with. */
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

/** Queue one Align job per detector set and return their ids; a ConflictsError<AlignConflict> asks to confirm replacing outputs. */
export async function startAlignJob(payload: {
  saveDir: string;
  metadataOutputName: string;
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
      metadata_output_name: payload.metadataOutputName,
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
