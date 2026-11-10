import { request, requestJson } from "./http";
import type { DenoiseDimension } from "./denoise";

/** The settings of a Pretrain run (the packaged recipe of a 2D or 3D model, or the user's changes). */
export type PretrainSettings = {
  base_steps: number;
  deblur_steps: number;
  learning_rate: number;
  warmup_steps: number;
  base_batch_size: number;
  deblur_batch_size: number;
  patch_shape: [number, number, number];
  patch_overlap: [number, number, number];
  /** Save interval in steps; validation runs at the same interval. */
  save_interval: number;
  chs_hidden: number;
  depth: number;
  kernel_size: number;
  lambda_anchor: number;
  lambda_zero_consistency: number;
  sigma_ramp_steps: number;
  compile: boolean;
  mixed_precision: boolean;
};

export type PretrainConflict = { outputDir: string; outputName: string; kind?: string };

type PretrainSet = { primaryDir: string; secondaryDir: string };

export type StartPretrainPayload = {
  saveDir: string;
  modelName: string;
  trainingSets: PretrainSet[];
  validationSets: PretrainSet[];
  dimension: DenoiseDimension;
  base: boolean;
  deblur: boolean;
  /** Deblur without Base: the base model file the deblur model is trained on. */
  baseCheckpoint?: string;
  /** Pixels per axis (Z, Y, X in 3D; Y, X in 2D); required with deblur. */
  sigmaMax?: number[];
  settings: PretrainSettings;
  gpuIndices: number[];
  overwrite: boolean;
};

export async function getPretrainDefaults(
  dimension: DenoiseDimension,
  options?: { signal?: AbortSignal },
): Promise<PretrainSettings> {
  return requestJson<PretrainSettings>(
    `/api/jobs/pretrain/defaults?dimension=${dimension}`,
    "Loading the Pretrain defaults failed",
    { signal: options?.signal },
  );
}

/** Queue a Pretrain job; a ConflictsError<PretrainConflict> asks to confirm replacing outputs. */
export async function startPretrainJob(payload: StartPretrainPayload): Promise<void> {
  const sets = (items: PretrainSet[]) =>
    items.map((item) => ({ primary_dir: item.primaryDir, secondary_dir: item.secondaryDir }));
  const { settings } = payload;
  await request("/api/jobs/pretrain/start?queue=true", "Start Pretrain failed", {
    conflicts: true,
    body: {
      save_dir: payload.saveDir,
      model_name: payload.modelName,
      training_sets: sets(payload.trainingSets),
      validation_sets: sets(payload.validationSets),
      dimension: payload.dimension,
      base: payload.base,
      deblur: payload.deblur,
      base_checkpoint: payload.baseCheckpoint ?? null,
      sigma_max: payload.sigmaMax ?? null,
      // Every setting is sent, so the job runs exactly what the page shows.
      base_steps: settings.base_steps,
      deblur_steps: settings.deblur_steps,
      learning_rate: settings.learning_rate,
      warmup_steps: settings.warmup_steps,
      base_batch_size: settings.base_batch_size,
      deblur_batch_size: settings.deblur_batch_size,
      patch_shape: settings.patch_shape,
      patch_overlap: settings.patch_overlap,
      save_interval: settings.save_interval,
      chs_hidden: settings.chs_hidden,
      depth: settings.depth,
      kernel_size: settings.kernel_size,
      lambda_anchor: settings.lambda_anchor,
      lambda_zero_consistency: settings.lambda_zero_consistency,
      sigma_ramp_steps: settings.sigma_ramp_steps,
      use_compile: settings.compile,
      mixed_precision: settings.mixed_precision,
      gpu_indices: payload.gpuIndices,
      overwrite: payload.overwrite,
    },
  });
}

/** Continue a stopped or failed Pretrain job from its stages' last saves. */
export async function resumePretrainJob(jobId: string): Promise<void> {
  await request("/api/jobs/pretrain/resume?queue=true", "Resume Pretrain failed", { body: { job_id: jobId } });
}
