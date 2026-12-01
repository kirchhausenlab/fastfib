import { HttpError, request, requestJson } from "./http";
import type { AlignDatasetPairInput, ValidateAlignDatasetsResponse } from "./align";

export type DenoiseDimension = "2d" | "3d";
export type DenoiseModelSource = "bundled" | "saved";

export type DenoiseConflict = { outputDir: string; outputName: string; kind?: string };

export type ValidateDenoiseDatasetsResponse = ValidateAlignDatasetsResponse;

export async function validateDenoiseDatasets(
  pairs: AlignDatasetPairInput[],
  options?: { signal?: AbortSignal },
): Promise<ValidateDenoiseDatasetsResponse> {
  return requestJson<ValidateDenoiseDatasetsResponse>(
    "/api/align/validate-datasets",
    "Validate Denoise datasets failed",
    {
      body: {
        pairs: pairs.map((pair) => ({
          primary_dir: pair.primaryDir,
          secondary_dir: pair.secondaryDir || null,
        })),
        consumer: "denoise",
      },
      signal: options?.signal,
    },
  );
}

export type DenoiseCheckpointInfo = {
  path: string;
  kind: "base" | "deblur";
  dimension: DenoiseDimension;
  sigmaMax: number[] | null;
};

export type DenoiseDefaults = {
  baseFinetuneBatchSize: number;
  baseFinetuneIterations: number;
  deblurFinetuneBatchSize: number;
  deblurFinetuneIterations: number;
  inferenceBatchSize: number;
  inferenceQuantiles: [number, number];
};

export async function getDenoiseDefaults(
  dimension: DenoiseDimension,
  options?: { signal?: AbortSignal },
): Promise<DenoiseDefaults> {
  const raw = await requestJson<{
    base_finetune_batch_size: number;
    base_finetune_iterations: number;
    deblur_finetune_batch_size: number;
    deblur_finetune_iterations: number;
    inference_batch_size: number;
    inference_quantiles: [number, number];
  }>(`/api/jobs/denoise/defaults?dimension=${dimension}`, "Loading the Denoise defaults failed", {
    signal: options?.signal,
  });
  return {
    baseFinetuneBatchSize: raw.base_finetune_batch_size,
    baseFinetuneIterations: raw.base_finetune_iterations,
    deblurFinetuneBatchSize: raw.deblur_finetune_batch_size,
    deblurFinetuneIterations: raw.deblur_finetune_iterations,
    inferenceBatchSize: raw.inference_batch_size,
    inferenceQuantiles: raw.inference_quantiles,
  };
}

export type BundledDenoiseModel = {
  id: string;
  label: string;
  dimension: DenoiseDimension;
  name: string;
  direction: "se-bse" | "bse-se";
  sigmaMax: number[] | null;
  error: string | null;
};

export async function listBundledDenoiseModels(options?: { signal?: AbortSignal }): Promise<BundledDenoiseModel[]> {
  return requestJson<BundledDenoiseModel[]>("/api/jobs/denoise/bundled-models", "Listing the bundled models failed", {
    signal: options?.signal,
  });
}

export async function inspectDenoiseCheckpoint(
  path: string,
  options?: { signal?: AbortSignal },
): Promise<DenoiseCheckpointInfo> {
  try {
    return await requestJson<DenoiseCheckpointInfo>(
      "/api/jobs/denoise/inspect-checkpoint",
      "Reading the checkpoint failed",
      { body: { path }, signal: options?.signal },
    );
  } catch (error) {
    if (error instanceof HttpError && error.detail) throw new Error(error.detail, { cause: error });
    throw error;
  }
}

export async function startDenoiseJob(payload: {
  saveDir: string;
  pairs: Array<{
    primaryDir: string;
    secondaryDir?: string;
    outputName: string;
  }>;
  modelSource: DenoiseModelSource;
  bundledModel?: string;
  checkpointPath?: string;
  finetune: boolean;
  deblur: boolean;
  deblurStrength?: number[];
  outputBits: 8 | 16;
  compress: boolean;
  gpuIndices: number[];
  useCompile: boolean;
  baseFinetuneBatchSize: number;
  baseFinetuneIterations: number;
  deblurFinetuneBatchSize: number;
  deblurFinetuneIterations: number;
  inferenceBatchSize: number;
  inferenceQuantiles: [number, number];
  deleteDataset: boolean;
  overwrite: boolean;
}): Promise<void> {
  await request("/api/jobs/denoise/start?queue=true", "Start Denoise failed", {
    conflicts: true,
    body: {
      save_dir: payload.saveDir,
      pairs: payload.pairs.map((pair) => ({
        primary_dir: pair.primaryDir,
        secondary_dir: pair.secondaryDir ?? null,
        output_name: pair.outputName,
      })),
      model_source: payload.modelSource,
      bundled_model: payload.bundledModel ?? null,
      checkpoint_path: payload.checkpointPath ?? null,
      finetune: payload.finetune,
      deblur: payload.deblur,
      deblur_strength: payload.deblurStrength ?? null,
      output_bits: payload.outputBits,
      compress: payload.compress,
      gpu_indices: payload.gpuIndices,
      use_compile: payload.useCompile,
      base_finetune_batch_size: payload.baseFinetuneBatchSize,
      base_finetune_iterations: payload.baseFinetuneIterations,
      deblur_finetune_batch_size: payload.deblurFinetuneBatchSize,
      deblur_finetune_iterations: payload.deblurFinetuneIterations,
      inference_batch_size: payload.inferenceBatchSize,
      inference_quantiles: payload.inferenceQuantiles,
      delete_dataset: payload.deleteDataset,
      overwrite: payload.overwrite,
    },
  });
}
