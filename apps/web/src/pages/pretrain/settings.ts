import type { DenoiseDimension } from "../../api/denoise";
import type { PretrainSettings } from "../../api/pretrain";

/** Number fields as typed (strings), switches as booleans; see ``toSettings``. */
export type PretrainForm = {
  baseSteps: string;
  deblurSteps: string;
  learningRate: string;
  warmupSteps: string;
  baseBatch: string;
  deblurBatch: string;
  patch: [string, string, string];
  overlap: [string, string, string];
  saveInterval: string;
  hidden: string;
  depth: string;
  kernel: string;
  anchor: string;
  zeroConsistency: string;
  sigmaRamp: string;
  compile: boolean;
  mixedPrecision: boolean;
};

/** A training stage needs at least this many steps (as the server checks). */
export const MIN_STAGE_STEPS = 1000;

/** The model folder's name until the user edits it. */
export function defaultModelName(dimension: DenoiseDimension): string {
  return `pretrained_${dimension}`;
}

export function formFromSettings(settings: PretrainSettings): PretrainForm {
  const triple = (values: [number, number, number]) => values.map(String) as [string, string, string];
  return {
    baseSteps: String(settings.base_steps),
    deblurSteps: String(settings.deblur_steps),
    learningRate: String(settings.learning_rate),
    warmupSteps: String(settings.warmup_steps),
    baseBatch: String(settings.base_batch_size),
    deblurBatch: String(settings.deblur_batch_size),
    patch: triple(settings.patch_shape),
    overlap: triple(settings.patch_overlap),
    saveInterval: String(settings.save_interval),
    hidden: String(settings.chs_hidden),
    depth: String(settings.depth),
    kernel: String(settings.kernel_size),
    anchor: String(settings.lambda_anchor),
    zeroConsistency: String(settings.lambda_zero_consistency),
    sigmaRamp: String(settings.sigma_ramp_steps),
    compile: settings.compile,
    mixedPrecision: settings.mixed_precision,
  };
}

/** The settings under "Advanced options" (everything but the step counts). */
const ADVANCED_KEYS = [
  "learningRate",
  "warmupSteps",
  "baseBatch",
  "deblurBatch",
  "patch",
  "overlap",
  "saveInterval",
  "hidden",
  "depth",
  "kernel",
  "anchor",
  "zeroConsistency",
  "sigmaRamp",
  "compile",
  "mixedPrecision",
] as const;

/** How many advanced settings differ from the recipe. */
export function changedAdvancedSettings(form: PretrainForm, defaults: PretrainForm): number {
  return ADVANCED_KEYS.filter((key) => JSON.stringify(form[key]) !== JSON.stringify(defaults[key])).length;
}

/** ``form`` with the advanced settings of ``defaults`` (the step counts are kept). */
export function withDefaultAdvanced(form: PretrainForm, defaults: PretrainForm): PretrainForm {
  const next = { ...form };
  for (const key of ADVANCED_KEYS) (next as Record<string, unknown>)[key] = defaults[key];
  return next;
}

function integer(value: string, label: string, minimum: number): number | string {
  const parsed = Number(value.trim());
  if (value.trim() === "" || !Number.isInteger(parsed) || parsed < minimum) {
    return `${label} must be a whole number of at least ${minimum}.`;
  }
  return parsed;
}

function number(
  value: string,
  label: string,
  { min, exclusive }: { min: number; exclusive: boolean },
): number | string {
  const parsed = Number(value.trim());
  if (value.trim() === "" || !Number.isFinite(parsed) || (exclusive ? parsed <= min : parsed < min)) {
    return `${label} must be a number ${exclusive ? "greater than" : "of at least"} ${min}.`;
  }
  return parsed;
}

/**
 * The settings to send, or the first problem. Only the stages that run are checked for their steps;
 * the deblur sigma ramp must be shorter than the deblur training, the warmup shorter than every stage.
 */
export function toSettings(
  form: PretrainForm,
  { dimension, base, deblur }: { dimension: DenoiseDimension; base: boolean; deblur: boolean },
): { settings: PretrainSettings } | { error: string } {
  const values: Record<string, number | string> = {
    base_steps: integer(form.baseSteps, "Base steps", MIN_STAGE_STEPS),
    deblur_steps: integer(form.deblurSteps, "Deblur steps", MIN_STAGE_STEPS),
    learning_rate: number(form.learningRate, "Learning rate", { min: 0, exclusive: true }),
    warmup_steps: integer(form.warmupSteps, "Warmup steps", 0),
    base_batch_size: integer(form.baseBatch, "Base batch size", 1),
    deblur_batch_size: integer(form.deblurBatch, "Deblur batch size", 1),
    save_interval: integer(form.saveInterval, "Save interval", 1),
    chs_hidden: integer(form.hidden, "Hidden channels", 1),
    depth: integer(form.depth, "Depth", 1),
    kernel_size: integer(form.kernel, "Kernel size", 1),
    lambda_anchor: number(form.anchor, "Anchor weight", { min: 0, exclusive: false }),
    lambda_zero_consistency: number(form.zeroConsistency, "Zero-consistency weight", { min: 0, exclusive: false }),
    sigma_ramp_steps: integer(form.sigmaRamp, "Sigma ramp steps", 0),
  };
  const warmup = typeof values.warmup_steps === "number" ? values.warmup_steps : 0;
  const sigmaRamp = typeof values.sigma_ramp_steps === "number" ? values.sigma_ramp_steps : 0;
  if (!base) values.base_steps = Math.max(MIN_STAGE_STEPS, warmup + 1);
  if (!deblur) values.deblur_steps = Math.max(MIN_STAGE_STEPS, warmup + 1, sigmaRamp + 1);
  const problem = Object.values(values).find((value): value is string => typeof value === "string");
  if (problem) return { error: problem };

  const triple = (items: [string, string, string], label: string, minimum: number) => {
    const parsed = items.map((item) => Number(item.trim()));
    return parsed.every((value, idx) => items[idx].trim() !== "" && Number.isInteger(value) && value >= minimum)
      ? (parsed as [number, number, number])
      : `${label} must be three whole numbers of at least ${minimum} (Z, Y, X).`;
  };
  const patch = triple(form.patch, "Patch size", 1);
  if (typeof patch === "string") return { error: patch };
  const overlap = triple(form.overlap, "Patch overlap", 0);
  if (typeof overlap === "string") return { error: overlap };
  if (overlap.some((value, idx) => value >= patch[idx]))
    return { error: "Each patch overlap must be smaller than the patch size." };
  if (dimension === "2d" && (patch[0] !== 1 || overlap[0] !== 0)) {
    return { error: "A 2D model works on single planes: the patch's Z size must be 1 and its Z overlap 0." };
  }

  const settings: PretrainSettings = {
    base_steps: values.base_steps as number,
    deblur_steps: values.deblur_steps as number,
    learning_rate: values.learning_rate as number,
    warmup_steps: values.warmup_steps as number,
    base_batch_size: values.base_batch_size as number,
    deblur_batch_size: values.deblur_batch_size as number,
    patch_shape: patch,
    patch_overlap: overlap,
    save_interval: values.save_interval as number,
    chs_hidden: values.chs_hidden as number,
    depth: values.depth as number,
    kernel_size: values.kernel_size as number,
    lambda_anchor: values.lambda_anchor as number,
    lambda_zero_consistency: values.lambda_zero_consistency as number,
    sigma_ramp_steps: values.sigma_ramp_steps as number,
    compile: form.compile,
    mixed_precision: form.mixedPrecision,
  };
  if (
    (base && settings.warmup_steps >= settings.base_steps) ||
    (deblur && settings.warmup_steps >= settings.deblur_steps)
  ) {
    return { error: "The warmup must be shorter than every trained stage." };
  }
  if (deblur && settings.sigma_ramp_steps >= settings.deblur_steps) {
    return { error: "The deblur sigma ramp must be shorter than the deblur training." };
  }
  return { settings };
}
