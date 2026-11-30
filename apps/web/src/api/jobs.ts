import { request, requestJson } from "./http";
import type { MaskCval } from "./preprocess";

export type JobStatus = "queued" | "running" | "completed" | "failed" | "halted";

/** Progress of jobs run as subprocess stages, reported by the stages themselves. */
type StagedJobProgress = {
  /** Completed share of the whole job, 0–1. */
  fraction: number | null;
  /** Current step of the running stage, such as "fit 412/928". */
  step: string | null;
  /** Remaining time of the whole job; null until every remaining stage can be estimated. */
  etaSeconds: number | null;
  /** Remaining time of the running stage. */
  stageEtaSeconds: number | null;
};

type RoiSaveJobSummary = {
  jobId: string;
  type: "roi-save";
  status: JobStatus;
  createdAtMs: number;
  startedAtMs: number | null;
  finishedAtMs: number | null;
  processed: number;
  total: number;
  error: string | null;
  saveDir: string;
  datasets: Array<{ source_dir: string; save_to: string }>;
  roi: { x0: number; x1: number; y0: number; y1: number; z0: number; z1: number };
  /** As recorded: a number, "NaN" or "none". */
  maskCval: string;
  addedPadding: number;
  outputBits: 8 | 16 | null;
  windowQuantiles: [number, number];
  /** Per dataset, once written: the conversion applied (types, formula, window). */
  conversions: Array<Record<string, unknown>> | null;
  interpolateScaleX: number;
  interpolateScaleY: number;
  invertLut: boolean;
  copyMetadataRisky: boolean;
  roundDownShapes: boolean;
  overwrite: boolean;
  current: string | null;
};

export type NeuroglancerConvertJobSummary = {
  jobId: string;
  type: "neuroglancer-convert";
  status: JobStatus;
  createdAtMs: number;
  startedAtMs: number | null;
  finishedAtMs: number | null;
  processed: number;
  total: number;
  error: string | null;
  current: string | null;
  etaSeconds: number | null;
  phase: string | null;
  datasetId: string;
  displayName: string;
  libraryRoot: string;
  outputDir: string;
  /** The export also holds a copy of each layer's source TIFFs (<name>_tiff/). */
  includeTiffs: boolean;
  layers: Array<{
    name: string;
    kind: "image" | "segmentation";
    source_dir: string;
    offset_xyz: [number, number, number];
    /** Segmentation layers only: "#rrggbb", or null. */
    color: string | null;
  }>;
  /** Labelled boxes with no data, in voxels. */
  boxes: Array<{ name: string; offset_xyz: [number, number, number]; size_xyz: [number, number, number] }>;
};

export type AlignJobSummary = {
  jobId: string;
  type: "align";
  status: JobStatus;
  createdAtMs: number;
  startedAtMs: number | null;
  finishedAtMs: number | null;
  processed: number;
  total: number;
  error: string | null;
  current: string | null;
  saveDir: string;
  options: {
    xy_nm: number;
    z_nm: number | null;
    /** null: on for pixels of at most 2 nm. */
    fine_fit: boolean | null;
    even: boolean;
    compress: boolean;
    output_bits: "keep" | 8 | 16;
    window_quantiles: [number, number];
    align_with: "both" | "primary" | "secondary";
    deformations: boolean;
    multi_separation: boolean;
    band_correction: boolean;
    remove_lean: boolean;
    keep_clipped: boolean;
    /** null: every GPU the server sees. */
    gpu_indices: number[] | null;
    settings: Record<string, number | number[]>;
  };
  /** The run's non-zero warning counts (its status.json "warnings"), such as unmatched slice pairs. */
  warnings: Record<string, number>;
  pairs: Array<{
    primary_dir: string;
    secondary_dir: string;
    primary_output_name: string;
    primary_output_dir: string;
    secondary_output_name: string;
    secondary_output_dir: string;
    /** The run's folder, in the record of the first written output. */
    run_dir: string;
    /** The records (fastfib/<output name>) of the written outputs, the one holding the run first. */
    record_dirs: string[];
  }>;
  overwrite: boolean;
  /** One submission with several pairs runs as one job per pair: this is pair batchIndex of batchSize. */
  batchIndex: number;
  batchSize: number;
  logTail: string[];
} & StagedJobProgress;

export type DenoiseJobSummary = {
  jobId: string;
  type: "denoise";
  status: JobStatus;
  createdAtMs: number;
  startedAtMs: number | null;
  finishedAtMs: number | null;
  processed: number;
  total: number;
  error: string | null;
  current: string | null;
  saveDir: string;
  /** The files the outputs share (denoise/ in the first output's record, linked from the others). */
  workDir: string;
  configPath: string;
  manifestPath: string;
  pairs: Array<{
    primary_dir: string;
    secondary_dir: string;
    output_name: string;
    output_dir: string;
    /** The output's record (fastfib/<output name>). */
    record_dir: string;
    /** Config and log of this pair's inference. */
    run_dir: string;
    config_path: string;
  }>;
  dimension: "2d" | "3d";
  /** A bundled model's label or the checkpoint file. */
  modelName: string;
  modelSource: "bundled" | "saved";
  checkpointPath: string;
  checkpointMetadata: Record<string, unknown>;
  finalCheckpointPath: string;
  finetune: boolean;
  deblur: boolean;
  gpuIndices: number[];
  useCompile: boolean;
  baseFinetuneBatchSize: number;
  baseFinetuneIterations: number;
  deblurFinetuneBatchSize: number;
  deblurFinetuneIterations: number;
  inferenceBatchSize: number;
  inferenceQuantiles: [number, number];
  /** Largest deblur strength per axis the checkpoint was trained for; null without deblur. */
  sigmaMax: number[] | null;
  /** Set whenever deblur is on. */
  deblurStrength: number[] | null;
  outputBits: 8 | 16;
  compress: boolean;
  deleteDataset: boolean;
  datasetDeleted: boolean;
  /** Problems that did not fail the job, such as prepared data that could not be deleted. */
  warnings: string[];
  overwrite: boolean;
  logTail: string[];
} & StagedJobProgress;

export type PretrainJobSummary = {
  jobId: string;
  type: "pretrain";
  status: JobStatus;
  createdAtMs: number;
  startedAtMs: number | null;
  finishedAtMs: number | null;
  processed: number;
  total: number;
  error: string | null;
  current: string | null;
  saveDir: string;
  modelName: string;
  /** The run's folder: prepared data, train/ and train_deblur/. */
  runDir: string;
  dimension: "2d" | "3d";
  base: boolean;
  deblur: boolean;
  /** Deblur without Base: the base model it is trained on. */
  baseCheckpoint: string | null;
  sigmaMax: number[] | null;
  settings: Record<string, unknown> & { base_steps: number; deblur_steps: number };
  trainingSets: Array<{ primary_dir: string; secondary_dir: string }>;
  validationSets: Array<{ primary_dir: string; secondary_dir: string }>;
  gpuIndices: number[];
  /** The finished model: train_deblur/last.pt, or train/last.pt without deblur. */
  finalCheckpointPath: string;
  /** The job continued an earlier stopped or failed run. */
  resumed: boolean;
  logTail: string[];
} & StagedJobProgress;

export type JobSummary =
  RoiSaveJobSummary | NeuroglancerConvertJobSummary | AlignJobSummary | DenoiseJobSummary | PretrainJobSummary;

type ListJobsResponse = { jobs: JobSummary[]; nowMs: number };

export type RoiSaveConflict = { sourceDir: string; outputDir: string; saveTo: string };

export async function listJobs(options?: { signal?: AbortSignal }): Promise<ListJobsResponse> {
  return requestJson<ListJobsResponse>("/api/jobs/list", "List jobs failed", { signal: options?.signal });
}

export async function clearFinishedJobs(): Promise<void> {
  await request("/api/jobs/clear", "Clear jobs failed", { method: "POST" });
}

export async function cancelJob(jobId: string): Promise<void> {
  await request("/api/jobs/cancel", "Cancel job failed", { body: { job_id: jobId } });
}

export async function removeJob(jobId: string): Promise<void> {
  await request("/api/jobs/remove", "Remove job failed", { body: { job_id: jobId } });
}

/** Queue a Save ROI job; a ConflictsError<RoiSaveConflict> asks to confirm replacing outputs. */
export async function startRoiSaveJob(payload: {
  saveDir: string;
  datasets: Array<{ sourceDir: string; saveTo: string }>;
  roi: { x0: number; x1: number; y0: number; y1: number; z0: number; z1: number };
  maskCval: MaskCval;
  addedPadding: number;
  outputBits: 8 | 16;
  windowQuantiles: [number, number];
  interpolateScaleX: number;
  interpolateScaleY: number;
  invertLut: boolean;
  copyMetadataRisky: boolean;
  overwrite: boolean;
  roundDownShapes: boolean;
}): Promise<void> {
  await request("/api/jobs/roi-save/start?queue=true", "Start save ROI failed", {
    conflicts: true,
    body: {
      save_dir: payload.saveDir,
      datasets: payload.datasets.map((d) => ({ source_dir: d.sourceDir, save_to: d.saveTo })),
      x0: payload.roi.x0,
      x1: payload.roi.x1,
      y0: payload.roi.y0,
      y1: payload.roi.y1,
      z0: payload.roi.z0,
      z1: payload.roi.z1,
      mask_cval: payload.maskCval,
      added_padding: payload.addedPadding,
      output_bits: payload.outputBits,
      window_quantiles: payload.windowQuantiles,
      interpolate_x: payload.interpolateScaleX,
      interpolate_y: payload.interpolateScaleY,
      invert_lut: payload.invertLut,
      copy_metadata_risky: payload.copyMetadataRisky,
      overwrite: payload.overwrite,
      round_down_shapes: payload.roundDownShapes,
    },
  });
}
