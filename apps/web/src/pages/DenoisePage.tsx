import { useEffect, useId, useRef, useState } from "react";

import {
  getDenoiseDefaults,
  inspectDenoiseCheckpoint,
  listBundledDenoiseModels,
  startDenoiseJob,
  validateDenoiseDatasets,
} from "../api/denoise";
import type {
  BundledDenoiseModel,
  DenoiseCheckpointInfo,
  DenoiseConflict,
  DenoiseDefaults,
  DenoiseDimension,
  DenoiseModelSource,
  ValidateDenoiseDatasetsResponse,
} from "../api/denoise";
import GpuSelection, { parseGpuInput, useGpuInput } from "../components/GpuSelection";
import ServerDirectoryPicker from "../components/ServerDirectoryPicker";
import { axisNames, parseAxes } from "../lib/axes";
import { formatXyz } from "../lib/format";
import {
  isSafeSaveToName,
  parentPath,
  pathBasename,
  quotedName,
  RECORDS_DIR,
  resolvedPath,
  uniqueName,
} from "../lib/paths";
import { AdvancedOptions } from "../patterns/AdvancedOptions";
import { DETECTOR_LABELS, DetectorSetsInput, detectorSetTitle } from "../patterns/DatasetSelection";
import type { DetectorRole } from "../patterns/DatasetSelection";
import { OutputDirectory, OutputMap } from "../patterns/OutputSettings";
import { OverwriteDialog } from "../patterns/OverwriteDialog";
import { ValidationSummary } from "../patterns/ValidationSummary";
import { useDetectorSets, useQueuedSubmit, useSaveDirectory, useValidation } from "../patterns/workflowState";
import workflowStyles from "../patterns/Workflow.module.css";
import { Button } from "../ui/Button";
import { Checkbox, Field, NumberInput, SegmentedControl, TextInput } from "../ui/Controls";
import { Alert } from "../ui/Feedback";
import { ActionBar, Page, Panel } from "../ui/Layout";

type PickerTarget = { kind: "dataset"; pairId: string; role: DetectorRole } | { kind: "checkpoint" };

/** The Advanced fields as typed text: the Denoise template of a 2D or 3D model, read from the server. */
type AdvancedPreset = {
  baseBatch: string;
  baseIterations: string;
  deblurBatch: string;
  deblurIterations: string;
  inferenceBatch: string;
  lowerQuantile: string;
  upperQuantile: string;
};

function presetFromDefaults(defaults: DenoiseDefaults): AdvancedPreset {
  return {
    baseBatch: String(defaults.baseFinetuneBatchSize),
    baseIterations: String(defaults.baseFinetuneIterations),
    deblurBatch: String(defaults.deblurFinetuneBatchSize),
    deblurIterations: String(defaults.deblurFinetuneIterations),
    inferenceBatch: String(defaults.inferenceBatchSize),
    lowerQuantile: String(defaults.inferenceQuantiles[0]),
    upperQuantile: String(defaults.inferenceQuantiles[1]),
  };
}

// Shown until the templates are read.
const EMPTY_PRESET: AdvancedPreset = {
  baseBatch: "",
  baseIterations: "",
  deblurBatch: "",
  deblurIterations: "",
  inferenceBatch: "",
  lowerQuantile: "",
  upperQuantile: "",
};
type Direction = BundledDenoiseModel["direction"];
// Fine-tuning needs at least this many iterations: the deblur sigma ramp takes 500.
const MIN_ITERATIONS = 1000;

/** "3D · deblur model (sigma_max 6)" for a custom checkpoint, from its record. */
function describeCheckpoint(info: DenoiseCheckpointInfo): string {
  return [
    info.dimension.toUpperCase(),
    info.kind === "deblur" && info.sigmaMax ? `deblur model (sigma_max ${info.sigmaMax.join(", ")})` : "base model",
  ].join(" · ");
}

function defaultOutputNames(validation: ValidateDenoiseDatasetsResponse, dimension: DenoiseDimension) {
  const seen = new Set<string>([RECORDS_DIR]);
  return validation.pairs.map((pair, idx) => {
    const primaryPath = resolvedPath(pair.primary);
    const primaryBase = pathBasename(primaryPath) || `primary_${idx + 1}`;
    return uniqueName(`${primaryBase}_denoised_${dimension}`, seen);
  });
}

function parsePositiveInteger(
  value: string,
  label: string,
  setRunError: (value: string) => void,
  minimum = 1,
): number | null {
  const trimmed = value.trim();
  const parsed = /^\d+$/.test(trimmed) ? Number(trimmed) : Number.NaN;
  if (!Number.isSafeInteger(parsed) || parsed < minimum) {
    setRunError(minimum > 1 ? `${label} must be at least ${minimum}.` : `${label} must be a positive integer.`);
    return null;
  }
  return parsed;
}

function parseInferenceQuantiles(
  lowerValue: string,
  upperValue: string,
  setRunError: (value: string) => void,
): [number, number] | null {
  const lower = Number(lowerValue.trim());
  const upper = Number(upperValue.trim());
  if (lowerValue.trim() === "" || upperValue.trim() === "" || !Number.isFinite(lower) || !Number.isFinite(upper)) {
    setRunError("Output intensity lower and upper quantile must be numbers.");
    return null;
  }
  if (!(lower >= 0 && lower < upper && upper <= 1)) {
    setRunError("Output intensity lower and upper quantile must satisfy 0 ≤ lower < upper ≤ 1.");
    return null;
  }
  return [lower, upper];
}

type DenoiseRunPayload = Parameters<typeof startDenoiseJob>[0];
type DenoiseRunPairPayload = DenoiseRunPayload["pairs"][number];

export default function DenoisePage() {
  const {
    validation,
    run: runValidationRequest,
    fail: failValidation,
    reset: resetValidationState,
  } = useValidation<ValidateDenoiseDatasetsResponse>();
  const resetValidation = () => {
    resetValidationState();
    setRunError(null);
  };
  const detectorSets = useDetectorSets("pair", 1, resetValidation);
  const pairs = detectorSets.sets;
  const [pickerOpenFor, setPickerOpenFor] = useState<PickerTarget | null>(null);

  const [saveDirPickerOpen, setSaveDirPickerOpen] = useState(false);
  const [outputNames, setOutputNames] = useState<string[]>([]);
  const [dimension, setDimension] = useState<DenoiseDimension>("3d");
  const [modelSource, setModelSource] = useState<DenoiseModelSource>("bundled");
  const [checkpointPath, setCheckpointPath] = useState("");
  const [checkpointInfo, setCheckpointInfo] = useState<{
    loading: boolean;
    error: string | null;
    data: DenoiseCheckpointInfo | null;
  }>({ loading: false, error: null, data: null });
  const [finetune, setFinetune] = useState(true);
  const [deblur, setDeblur] = useState(false);
  // Deblur strength per axis of the model (Z, Y, X; Y, X in 2D), in pixels.
  const [deblurStrength, setDeblurStrength] = useState<string[]>([]);
  // A bundled model is chosen by its 2D/3D, name ("1 nm") and detector direction.
  const [bundledModels, setBundledModels] = useState<{
    loading: boolean;
    error: string | null;
    data: BundledDenoiseModel[] | null;
  }>({ loading: true, error: null, data: null });
  const [bundledName, setBundledName] = useState("1 nm");
  const [direction, setDirection] = useState<Direction>("se-bse");
  const [outputBits, setOutputBits] = useState<"8" | "16">("8");
  const [compress, setCompress] = useState(false);
  const [useCompile, setUseCompile] = useState(true);
  const [deleteDataset, setDeleteDataset] = useState(true);
  // The Advanced defaults of 2D and of 3D, from the server's Denoise templates.
  const [presets, setPresets] = useState<Record<DenoiseDimension, AdvancedPreset> | null>(null);
  const [presetsError, setPresetsError] = useState<string | null>(null);
  const [presetsAttempt, setPresetsAttempt] = useState(0);
  const [bundledModelsAttempt, setBundledModelsAttempt] = useState(0);
  const [baseFinetuneBatchSize, setBaseFinetuneBatchSize] = useState("");
  const [baseFinetuneIterations, setBaseFinetuneIterations] = useState("");
  const [deblurFinetuneBatchSize, setDeblurFinetuneBatchSize] = useState("");
  const [deblurFinetuneIterations, setDeblurFinetuneIterations] = useState("");
  const [inferenceBatchSize, setInferenceBatchSize] = useState("");
  const [lowerQuantile, setLowerQuantile] = useState("");
  const [upperQuantile, setUpperQuantile] = useState("");
  const gpus = useGpuInput();
  const checkpointNoteId = useId();
  // The 2D/3D whose batch presets and default output names are in place.
  const [appliedDimension, setAppliedDimension] = useState<DenoiseDimension>("3d");
  // The same value for the one-time load of the defaults, which may finish after a 2D/3D change.
  const appliedDimensionRef = useRef<DenoiseDimension>("3d");
  appliedDimensionRef.current = appliedDimension;
  // The model whose Deblur defaults are in place.
  const appliedModelRef = useRef<string | null>(null);
  const queue = useQueuedSubmit<DenoiseRunPayload, DenoiseConflict>(startDenoiseJob, () => "Denoise job queued.");
  const runBusy = queue.busy;
  const runError = queue.error;
  const setRunError = queue.setError;

  const validationPassed = Boolean(validation.data?.valid);
  // Outputs go next to the inputs unless a save directory is chosen for this validated set.
  const { saveDir: effectiveSaveDir, setSaveDir } = useSaveDirectory(
    validation.data,
    validation.data?.valid
      ? validation.data.pairs.flatMap((pair) =>
          [pair.primary, pair.secondary].flatMap((item) => (item ? [resolvedPath(item)] : [])),
        )
      : null,
  );
  const custom = modelSource === "saved";
  const customInfo = custom ? checkpointInfo.data : null;
  const bundledNames = [...new Set((bundledModels.data ?? []).map((model) => model.name))];
  const directionAvailable = (value: Direction) =>
    (bundledModels.data ?? []).some((model) => model.direction === value);
  const dimensionAvailable = (value: DenoiseDimension) =>
    (bundledModels.data ?? []).some((model) => model.dimension === value);
  const selectedBundled = custom
    ? null
    : ((bundledModels.data ?? []).find(
        (model) => model.dimension === dimension && model.name === bundledName && model.direction === direction,
      ) ?? null);
  const bundledProblem = custom
    ? null
    : bundledModels.loading
      ? "Loading the bundled models…"
      : bundledModels.error
        ? bundledModels.error
        : !selectedBundled
          ? "No bundled model for this choice."
          : selectedBundled.error;
  // The model's record decides 2D/3D (a bundled model's, or a custom checkpoint's once read).
  const modelDimension: DenoiseDimension | null = custom ? (customInfo?.dimension ?? null) : dimension;
  const effectiveDimension: DenoiseDimension = modelDimension ?? appliedDimension;
  const modelSigmaMax = custom ? customInfo?.sigmaMax : selectedBundled?.error ? null : selectedBundled?.sigmaMax;
  const sigmaMax = modelSigmaMax && modelSigmaMax.length ? modelSigmaMax : null;
  const canDeblur = sigmaMax !== null;
  const deblurBlockedReason =
    custom && customInfo?.kind === "base" ? "This checkpoint is a base model; it has no deblur model." : null;
  const everySetPaired = Boolean(validation.data?.pairs.every((pair) => pair.secondary));
  const finetuneBlockedReason = !everySetPaired
    ? "Fine-tuning learns from the pair of detectors; these sets have only one."
    : null;
  const effectiveFinetune = finetune && finetuneBlockedReason === null;
  const effectiveDeblur = deblur && canDeblur;
  const finetuneOptionsDisabled = runBusy || !effectiveFinetune;
  const pickerPair = pickerOpenFor?.kind === "dataset" ? pairs.find((pair) => pair.id === pickerOpenFor.pairId) : null;
  const pickerInitialPath =
    pickerOpenFor?.kind === "dataset"
      ? pickerOpenFor.role === "primary"
        ? (pickerPair?.primaryPath ?? null)
        : (pickerPair?.secondaryPath ?? null)
      : pickerOpenFor?.kind === "checkpoint"
        ? parentPath(checkpointPath)
        : null;
  const pickerTitle =
    pickerOpenFor?.kind === "dataset"
      ? `Choose the ${pickerOpenFor.role} detector directory`
      : pickerOpenFor?.kind === "checkpoint"
        ? "Choose a saved FastFIB checkpoint"
        : "Choose directory";

  const applyBatchPreset = (preset: AdvancedPreset) => {
    setBaseFinetuneBatchSize(preset.baseBatch);
    setBaseFinetuneIterations(preset.baseIterations);
    setDeblurFinetuneBatchSize(preset.deblurBatch);
    setDeblurFinetuneIterations(preset.deblurIterations);
    setInferenceBatchSize(preset.inferenceBatch);
  };

  // The Advanced defaults, read once from the Denoise templates and put in place for the current 2D/3D.
  useEffect(() => {
    const controller = new AbortController();
    const options = { signal: controller.signal };
    setPresetsError(null);
    Promise.all([getDenoiseDefaults("2d", options), getDenoiseDefaults("3d", options)])
      .then(([two, three]) => {
        if (controller.signal.aborted) return;
        const loaded = { "2d": presetFromDefaults(two), "3d": presetFromDefaults(three) };
        setPresets(loaded);
        setPresetsError(null);
        const preset = loaded[appliedDimensionRef.current];
        applyBatchPreset(preset);
        setLowerQuantile(preset.lowerQuantile);
        setUpperQuantile(preset.upperQuantile);
      })
      .catch((error) => {
        if (controller.signal.aborted) return;
        setPresetsError(error instanceof Error ? error.message : "Unknown error");
      });
    return () => controller.abort();
  }, [presetsAttempt]);

  // The bundled models, read once.
  useEffect(() => {
    const controller = new AbortController();
    setBundledModels({ loading: true, error: null, data: null });
    listBundledDenoiseModels({ signal: controller.signal })
      .then((data) => {
        if (controller.signal.aborted) return;
        setBundledModels({ loading: false, error: null, data });
      })
      .catch((error) => {
        if (controller.signal.aborted) return;
        setBundledModels({
          loading: false,
          error: error instanceof Error ? error.message : "Unknown error",
          data: null,
        });
      });
    return () => controller.abort();
  }, [bundledModelsAttempt]);

  // Deblur starts off for every model, its strength at the model's sigma_max. Applied only when the
  // model changes, not while a custom checkpoint is being read or when switching back to the same model.
  const modelKey = custom
    ? customInfo
      ? `custom:${customInfo.path}:${customInfo.kind}:${sigmaMax?.join(",")}`
      : null
    : selectedBundled
      ? `bundled:${selectedBundled.id}:${sigmaMax?.join(",")}`
      : null;
  useEffect(() => {
    if (modelKey === null || modelKey === appliedModelRef.current) return;
    appliedModelRef.current = modelKey;
    setDeblur(false);
    setDeblurStrength(sigmaMax === null ? [] : sigmaMax.map(String));
    // modelKey stands for the model; the other values are read when it changes.
  }, [modelKey]);

  // 2D/3D (chosen, or a custom checkpoint's) changes the batch presets and the default output names;
  // the validation stays. Names the user edited are kept.
  useEffect(() => {
    if (modelDimension === null || modelDimension === appliedDimension) return;
    // Before the templates are read there is nothing to apply; they are applied when they arrive.
    if (presets) applyBatchPreset(presets[modelDimension]);
    if (validation.data?.valid) {
      const before = defaultOutputNames(validation.data, appliedDimension);
      const after = defaultOutputNames(validation.data, modelDimension);
      setOutputNames((names) => names.map((name, idx) => (name === before[idx] ? after[idx] : name)));
    }
    setAppliedDimension(modelDimension);
    // Runs only when the model's 2D/3D changes.
  }, [modelDimension]);

  // Read what a custom checkpoint is as soon as its path settles.
  useEffect(() => {
    const path = checkpointPath.trim();
    if (!custom || !path) {
      setCheckpointInfo({ loading: false, error: null, data: null });
      return;
    }
    const controller = new AbortController();
    setCheckpointInfo({ loading: true, error: null, data: null });
    const timer = window.setTimeout(async () => {
      try {
        const data = await inspectDenoiseCheckpoint(path, { signal: controller.signal });
        setCheckpointInfo({ loading: false, error: null, data });
      } catch (error) {
        if (controller.signal.aborted) return;
        setCheckpointInfo({
          loading: false,
          error: error instanceof Error ? error.message : "Unknown error",
          data: null,
        });
      }
    }, 400);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [checkpointPath, custom]);

  const advancedDefaults = presets ? presets[appliedDimension] : EMPTY_PRESET;
  const advancedIsDefault =
    useCompile &&
    deleteDataset &&
    baseFinetuneBatchSize === advancedDefaults.baseBatch &&
    baseFinetuneIterations === advancedDefaults.baseIterations &&
    deblurFinetuneBatchSize === advancedDefaults.deblurBatch &&
    deblurFinetuneIterations === advancedDefaults.deblurIterations &&
    inferenceBatchSize === advancedDefaults.inferenceBatch &&
    lowerQuantile === advancedDefaults.lowerQuantile &&
    upperQuantile === advancedDefaults.upperQuantile;
  const restoreAdvancedDefaults = () => {
    setUseCompile(true);
    setDeleteDataset(true);
    setBaseFinetuneBatchSize(advancedDefaults.baseBatch);
    setBaseFinetuneIterations(advancedDefaults.baseIterations);
    setDeblurFinetuneBatchSize(advancedDefaults.deblurBatch);
    setDeblurFinetuneIterations(advancedDefaults.deblurIterations);
    setInferenceBatchSize(advancedDefaults.inferenceBatch);
    setLowerQuantile(advancedDefaults.lowerQuantile);
    setUpperQuantile(advancedDefaults.upperQuantile);
    setRunError(null);
  };

  const clearPair = (pairId: string) => {
    detectorSets.clear(pairId);
    setPickerOpenFor((target) => (target?.kind === "dataset" && target.pairId === pairId ? null : target));
  };

  const runValidation = async () => {
    const missing = pairs.findIndex((pair) => !pair.primaryPath?.trim());
    if (missing >= 0) {
      failValidation(`Choose the primary detector directory for set ${missing + 1}.`);
      return;
    }
    await runValidationRequest(
      (signal) =>
        validateDenoiseDatasets(
          pairs.map((pair) => ({
            primaryDir: pair.primaryPath?.trim() ?? "",
            secondaryDir: pair.secondaryPath?.trim() ?? "",
          })),
          { signal },
        ),
      (data) => {
        setPickerOpenFor(null);
        if (data.valid) setOutputNames(defaultOutputNames(data, appliedDimension));
        void gpus.refresh();
      },
    );
  };

  const buildPayload = (): DenoiseRunPayload | null => {
    if (!validation.data?.valid) return null;
    if (!presets) {
      setRunError(presetsError ?? "The default settings are still loading.");
      return null;
    }
    const dir = effectiveSaveDir.trim();
    if (!dir) {
      setRunError("Choose a save directory before running Denoise.");
      return null;
    }
    const selectedCheckpoint = checkpointPath.trim();
    if (custom && !selectedCheckpoint) {
      setRunError("Choose a custom checkpoint (.pt) before running Denoise.");
      return null;
    }
    if (custom && !customInfo) {
      setRunError(checkpointInfo.error ?? "The custom checkpoint is still being read.");
      return null;
    }
    if (!custom && (!selectedBundled || bundledProblem)) {
      setRunError(bundledProblem ?? "Choose a bundled model.");
      return null;
    }
    let strength: number[] | undefined;
    if (effectiveDeblur) {
      const parsed = parseAxes(deblurStrength, "deblur strength", sigmaMax);
      if (typeof parsed === "string") {
        setRunError(parsed);
        return null;
      }
      strength = parsed;
    }

    const seenNames = new Set<string>();
    const checkOutputName = (nameValue: string | undefined, label: string): string | null => {
      const name = (nameValue ?? "").trim();
      if (!isSafeSaveToName(name)) {
        setRunError(`Invalid ${label}: ${quotedName(name)}.`);
        return null;
      }
      if (seenNames.has(name)) {
        setRunError(`Duplicate output folder name: ${JSON.stringify(name)}.`);
        return null;
      }
      seenNames.add(name);
      return name;
    };

    // Fine-tuning fields are checked only when they are used; otherwise their defaults are sent.
    const finetuneField = (value: string, fallback: string, label: string, used: boolean, minimum = 1) =>
      used ? parsePositiveInteger(value, label, setRunError, minimum) : Number(fallback);
    const deblurUsed = effectiveFinetune && effectiveDeblur;
    const baseBatch = finetuneField(
      baseFinetuneBatchSize,
      advancedDefaults.baseBatch,
      "Base fine-tune batch size",
      effectiveFinetune,
    );
    if (baseBatch === null) return null;
    const baseIterations = finetuneField(
      baseFinetuneIterations,
      advancedDefaults.baseIterations,
      "Base iterations",
      effectiveFinetune,
      MIN_ITERATIONS,
    );
    if (baseIterations === null) return null;
    const deblurBatch = finetuneField(
      deblurFinetuneBatchSize,
      advancedDefaults.deblurBatch,
      "Deblur fine-tune batch size",
      deblurUsed,
    );
    if (deblurBatch === null) return null;
    const deblurIterations = finetuneField(
      deblurFinetuneIterations,
      advancedDefaults.deblurIterations,
      "Deblur iterations",
      deblurUsed,
      MIN_ITERATIONS,
    );
    if (deblurIterations === null) return null;
    const infBatch = parsePositiveInteger(inferenceBatchSize, "Inference batch size", setRunError);
    if (infBatch === null) return null;
    const inferenceQuantiles = parseInferenceQuantiles(lowerQuantile, upperQuantile, setRunError);
    if (inferenceQuantiles === null) return null;

    const gpuIndices = parseGpuInput(gpus.value);
    if (typeof gpuIndices === "string") {
      setRunError(gpuIndices);
      return null;
    }

    const payloadPairs: DenoiseRunPairPayload[] = [];
    for (const [idx, pair] of validation.data.pairs.entries()) {
      const primaryDir = resolvedPath(pair.primary);
      const secondaryDir = pair.secondary ? resolvedPath(pair.secondary) : undefined;
      if (!primaryDir) {
        setRunError("Validated detector set data is incomplete. Return and validate again.");
        return null;
      }
      const outputName = checkOutputName(outputNames[idx], `denoised output folder for set ${idx + 1}`);
      if (!outputName) return null;
      payloadPairs.push({ primaryDir, secondaryDir, outputName });
    }

    return {
      saveDir: dir,
      pairs: payloadPairs,
      modelSource,
      bundledModel: custom ? undefined : selectedBundled?.id,
      checkpointPath: custom ? selectedCheckpoint : undefined,
      finetune: effectiveFinetune,
      deblur: effectiveDeblur,
      deblurStrength: strength,
      outputBits: Number(outputBits) as 8 | 16,
      compress,
      gpuIndices,
      useCompile,
      baseFinetuneBatchSize: baseBatch,
      baseFinetuneIterations: baseIterations,
      deblurFinetuneBatchSize: deblurBatch,
      deblurFinetuneIterations: deblurIterations,
      inferenceBatchSize: infBatch,
      inferenceQuantiles,
      deleteDataset,
      overwrite: false,
    };
  };

  const submitDenoise = () => {
    setRunError(null);
    const payload = buildPayload();
    if (payload) void queue.submit(payload);
  };

  return (
    <Page
      title="Denoise"
      actions={
        validationPassed ? (
          <Button variant="secondary" disabled={runBusy} onClick={resetValidation}>
            Return
          </Button>
        ) : undefined
      }
    >
      {!validationPassed ? (
        <DetectorSetsInput
          sets={pairs}
          explanations={{
            primary: "Choose the detector stack to denoise.",
            secondary:
              "Choose its synchronized detector stack. Fine-tuning needs it; without it the set is denoised with an existing model.",
          }}
          onChoose={(pairId, role) => setPickerOpenFor({ kind: "dataset", pairId, role })}
          onClear={clearPair}
          onRemove={detectorSets.remove}
          onAdd={detectorSets.add}
          validating={validation.loading}
          onValidate={() => void runValidation()}
        />
      ) : null}

      {presetsError ? (
        <Alert tone="danger" role="alert">
          <div className={workflowStyles.alertWithAction}>
            <span>The default settings could not be loaded: {presetsError}</span>
            <Button variant="secondary" size="compact" onClick={() => setPresetsAttempt((n) => n + 1)}>
              Retry
            </Button>
          </div>
        </Alert>
      ) : null}

      {validation.error ? (
        <Alert tone="danger" role="alert">
          {validation.error}
        </Alert>
      ) : null}

      {validation.data ? (
        <>
          <ValidationSummary
            valid={validation.data.valid}
            title="Sets of paired detectors"
            reasons={validation.data.reasons}
            items={validation.data.pairs.map((pair, _idx, all) => ({
              key: String(pair.index),
              title: detectorSetTitle(pair.index, all.length),
              valid: pair.valid,
              paths: (["primary", "secondary"] as const)
                .filter((role) => role === "primary" || pair.secondary)
                .map((role) => {
                  const item = role === "primary" ? pair.primary : pair.secondary;
                  return `${DETECTOR_LABELS[role]}: ${resolvedPath(item)}`;
                }),
              meta: <span>XYZ {formatXyz(pair.xyzShapeExpected)}</span>,
              reasons: [...pair.reasons, ...pair.datasets.flatMap((item) => item.reasons)],
            }))}
          />

          {validation.data.valid ? (
            <Panel title="Denoising workflow" aria-label="Denoise options">
              <div className={workflowStyles.settingRow} aria-label="Model checkpoint">
                <div className={workflowStyles.subheading}>Model checkpoint</div>
                <SegmentedControl
                  value={modelSource}
                  label="Model checkpoint"
                  onChange={(next: DenoiseModelSource) => {
                    setModelSource(next);
                    setRunError(null);
                  }}
                  options={[
                    {
                      value: "bundled",
                      label: "Pretrained",
                      explanation: "The models included with FastFIB.",
                      disabled: runBusy,
                    },
                    {
                      value: "saved",
                      label: "Custom",
                      explanation: "A checkpoint saved by an earlier run (.pt).",
                      disabled: runBusy,
                    },
                  ]}
                />
                {custom ? (
                  <>
                    <Button
                      variant="secondary"
                      disabled={runBusy}
                      onClick={() => setPickerOpenFor({ kind: "checkpoint" })}
                    >
                      Choose .pt file
                    </Button>
                    <TextInput
                      mono
                      aria-label="Checkpoint path"
                      aria-describedby={checkpointNoteId}
                      aria-invalid={checkpointInfo.error ? true : undefined}
                      className={workflowStyles.checkpointPath}
                      value={checkpointPath}
                      disabled={runBusy}
                      placeholder="/path/to/last.pt"
                      onChange={(event) => {
                        setCheckpointPath(event.target.value);
                        setRunError(null);
                      }}
                    />
                    <span
                      id={checkpointNoteId}
                      className={workflowStyles.rowNote}
                      role={checkpointInfo.error ? "alert" : "status"}
                    >
                      {checkpointInfo.loading
                        ? "Reading the checkpoint…"
                        : checkpointInfo.error
                          ? checkpointInfo.error
                          : customInfo
                            ? describeCheckpoint(customInfo)
                            : null}
                    </span>
                  </>
                ) : (
                  <>
                    <SegmentedControl
                      value={dimension}
                      label="Model dimensionality"
                      onChange={(next) => {
                        setDimension(next);
                        setRunError(null);
                      }}
                      options={[
                        {
                          value: "2d",
                          label: "2D",
                          explanation: dimensionAvailable("2d")
                            ? "Process each XY plane on its own."
                            : "No bundled 2D models yet; a custom 2D checkpoint can be used.",
                          disabled: runBusy || !dimensionAvailable("2d"),
                        },
                        {
                          value: "3d",
                          label: "3D",
                          explanation: dimensionAvailable("3d")
                            ? "Process neighbouring planes together as a volume."
                            : "No bundled 3D models yet; a custom 3D checkpoint can be used.",
                          disabled: runBusy || !dimensionAvailable("3d"),
                        },
                      ]}
                    />
                    <SegmentedControl
                      value={bundledName}
                      label="Pretrained model"
                      onChange={(next) => {
                        setBundledName(next);
                        setRunError(null);
                      }}
                      options={(bundledNames.length ? bundledNames : [bundledName]).map((name) => ({
                        value: name,
                        label: name,
                        explanation: `The bundled ${name} models.`,
                        disabled: runBusy || !bundledNames.length,
                      }))}
                    />
                    <SegmentedControl
                      value={direction}
                      label="Detector direction"
                      onChange={(next) => {
                        setDirection(next);
                        setRunError(null);
                      }}
                      options={(["se-bse", "bse-se"] as const).map((value) => {
                        const label = value === "se-bse" ? "SE → BSE" : "BSE → SE";
                        const available = directionAvailable(value);
                        return {
                          value,
                          label,
                          explanation: available
                            ? value === "se-bse"
                              ? "Models that take the SE detector as input and learn from the BSE detector."
                              : "Models that take the BSE detector as input and learn from the SE detector."
                            : `No ${label} models yet.`,
                          disabled: runBusy || !available,
                        };
                      })}
                    />
                    {bundledProblem ? (
                      <span
                        className={workflowStyles.rowNote}
                        role={bundledModels.error || selectedBundled?.error ? "alert" : "status"}
                      >
                        {bundledProblem}
                      </span>
                    ) : null}
                    {bundledModels.error ? (
                      <Button variant="secondary" size="compact" onClick={() => setBundledModelsAttempt((n) => n + 1)}>
                        Retry
                      </Button>
                    ) : null}
                  </>
                )}
              </div>

              <div className={workflowStyles.settingRow} aria-label="Routine">
                <div className={workflowStyles.subheading}>Routine</div>
                <SegmentedControl
                  value={effectiveFinetune ? "finetune" : "inference"}
                  label="Routine"
                  onChange={(next: "finetune" | "inference") => {
                    setFinetune(next === "finetune");
                    setRunError(null);
                  }}
                  options={[
                    {
                      value: "finetune",
                      label: "Fine-tune and inference",
                      explanation: "Adapt the model to these detector pairs, then denoise.",
                      disabled: runBusy || finetuneBlockedReason !== null,
                    },
                    {
                      value: "inference",
                      label: "Inference only",
                      explanation: "Denoise with the model as it is.",
                      disabled: runBusy,
                    },
                  ]}
                />
                {finetuneBlockedReason ? <span className={workflowStyles.rowNote}>{finetuneBlockedReason}</span> : null}
              </div>

              <div className={workflowStyles.settingRow} aria-label="Deblur">
                <div className={workflowStyles.subheading}>Deblur</div>
                <Checkbox
                  label="Enable"
                  explanation="Sharpen the denoised result with the deblur model."
                  checked={effectiveDeblur}
                  disabled={runBusy || !canDeblur}
                  onChange={(event) => {
                    setDeblur(event.target.checked);
                    setRunError(null);
                  }}
                />
                {sigmaMax ? <span className={workflowStyles.axisLabel}>Strength (px)</span> : null}
                {(sigmaMax ?? []).map((limit, idx) => {
                  const axis = axisNames(effectiveDimension)[idx] ?? String(idx);
                  return (
                    <Field
                      key={axis}
                      inline
                      label={axis}
                      explanation={`How strongly to deblur along ${axis}, in pixels: up to ${limit}, the most this model was trained for (0: no deblur along ${axis}).`}
                      className={workflowStyles.axisField}
                    >
                      <NumberInput
                        aria-label={`Strength ${axis} (px)`}
                        min={0}
                        max={limit}
                        step="any"
                        value={deblurStrength[idx] ?? ""}
                        disabled={runBusy || !effectiveDeblur}
                        onChange={(event) => {
                          setDeblurStrength(deblurStrength.map((value, i) => (i === idx ? event.target.value : value)));
                          setRunError(null);
                        }}
                      />
                    </Field>
                  );
                })}
                {deblurBlockedReason ? <span className={workflowStyles.rowNote}>{deblurBlockedReason}</span> : null}
              </div>

              <GpuSelection
                status={gpus.status}
                value={gpus.value}
                onChange={(value) => {
                  gpus.setValue(value);
                  setRunError(null);
                }}
                onRetry={() => void gpus.refresh()}
                disabled={runBusy}
                jobLabel="denoise job"
                label="Denoise GPU selection"
              />

              <OutputDirectory
                value={effectiveSaveDir}
                disabled={runBusy}
                onChoose={() => setSaveDirPickerOpen(true)}
              />

              <OutputMap
                rows={[
                  ...validation.data.pairs.map((pair, idx) => ({
                    key: `denoise-${pair.index}`,
                    source: `${resolvedPath(pair.primary)} denoised`,
                    value: outputNames[idx] ?? "",
                    label: `Set ${idx + 1} output folder`,
                    disabled: runBusy,
                    onChange: (value: string) => {
                      setOutputNames((prev) => {
                        const next = [...prev];
                        next[idx] = value;
                        return next;
                      });
                      setRunError(null);
                    },
                  })),
                ]}
              />

              <div className={workflowStyles.settingRow} aria-label="Saved data">
                <div className={workflowStyles.subheading}>Saved data</div>
                <Checkbox
                  label="Compress"
                  explanation="Lossless compression (deflate): the same pixels in smaller files, slower to write and read. 16-bit data compresses poorly: its fractional part is mostly noise."
                  checked={compress}
                  disabled={runBusy}
                  onChange={(event) => {
                    setCompress(event.target.checked);
                    setRunError(null);
                  }}
                />
                <SegmentedControl
                  value={outputBits}
                  label="Bit depth of the saved data"
                  onChange={(next) => {
                    setOutputBits(next);
                    setRunError(null);
                  }}
                  options={[
                    {
                      value: "8",
                      label: "8-bit",
                      explanation: "Values 0–254; masked pixels 255.",
                      disabled: runBusy,
                    },
                    {
                      value: "16",
                      label: "16-bit",
                      explanation: "Values 0–65534; masked pixels 65535. Keeps finer intensity steps.",
                      disabled: runBusy,
                    },
                  ]}
                />
              </div>

              <AdvancedOptions
                isDefault={advancedIsDefault}
                onRestoreDefaults={restoreAdvancedDefaults}
                disabled={runBusy}
              >
                <div className={workflowStyles.advancedGroups}>
                  <section className={workflowStyles.advancedGroup} aria-label="Denoise advanced options">
                    <div className={workflowStyles.groupTitle}>Denoising</div>
                    <div className={workflowStyles.controlGrid}>
                      <Checkbox
                        label="Use torch.compile"
                        explanation="Compile model operations for faster repeated execution; startup may take longer."
                        checked={useCompile}
                        disabled={runBusy}
                        onChange={(event) => {
                          setUseCompile(event.target.checked);
                          setRunError(null);
                        }}
                      />
                      <Field
                        label="Base batch"
                        explanation="Number of samples processed together while fine-tuning the base denoiser."
                      >
                        <NumberInput
                          min={1}
                          value={baseFinetuneBatchSize}
                          disabled={finetuneOptionsDisabled}
                          onChange={(event) => {
                            setBaseFinetuneBatchSize(event.target.value);
                            setRunError(null);
                          }}
                        />
                      </Field>
                      <Field
                        label="Base iterations"
                        explanation="Number of training steps used to fine-tune the base denoiser."
                      >
                        <NumberInput
                          min={MIN_ITERATIONS}
                          value={baseFinetuneIterations}
                          disabled={finetuneOptionsDisabled}
                          onChange={(event) => {
                            setBaseFinetuneIterations(event.target.value);
                            setRunError(null);
                          }}
                        />
                      </Field>
                      <Field
                        label="Deblur batch"
                        explanation="Number of samples processed together while fine-tuning deblurring."
                      >
                        <NumberInput
                          min={1}
                          value={deblurFinetuneBatchSize}
                          disabled={finetuneOptionsDisabled || !effectiveDeblur}
                          onChange={(event) => {
                            setDeblurFinetuneBatchSize(event.target.value);
                            setRunError(null);
                          }}
                        />
                      </Field>
                      <Field
                        label="Deblur iterations"
                        explanation="Number of training steps used to fine-tune deblurring."
                      >
                        <NumberInput
                          min={MIN_ITERATIONS}
                          value={deblurFinetuneIterations}
                          disabled={finetuneOptionsDisabled || !effectiveDeblur}
                          onChange={(event) => {
                            setDeblurFinetuneIterations(event.target.value);
                            setRunError(null);
                          }}
                        />
                      </Field>
                      <Field
                        label="Inference batch"
                        explanation="Number of samples denoised together during inference. Lower this if GPU memory is limited."
                      >
                        <NumberInput
                          min={1}
                          value={inferenceBatchSize}
                          disabled={runBusy}
                          onChange={(event) => {
                            setInferenceBatchSize(event.target.value);
                            setRunError(null);
                          }}
                        />
                      </Field>
                    </div>
                  </section>
                  <section className={workflowStyles.advancedGroup} aria-label="Denoise output intensity options">
                    <div className={workflowStyles.groupTitle}>Output intensity</div>
                    <div className={workflowStyles.controlGrid}>
                      <Field
                        label="Lower quantile"
                        explanation="Denoised intensity quantile saved as black; darker values are clipped. The lowest value across inference batches is used."
                      >
                        <NumberInput
                          min={0}
                          max={1}
                          step="any"
                          value={lowerQuantile}
                          disabled={runBusy}
                          onChange={(event) => {
                            setLowerQuantile(event.target.value);
                            setRunError(null);
                          }}
                        />
                      </Field>
                      <Field
                        label="Upper quantile"
                        explanation="Denoised intensity quantile saved as white; brighter values are clipped. The highest value across inference batches is used."
                      >
                        <NumberInput
                          min={0}
                          max={1}
                          step="any"
                          value={upperQuantile}
                          disabled={runBusy}
                          onChange={(event) => {
                            setUpperQuantile(event.target.value);
                            setRunError(null);
                          }}
                        />
                      </Field>
                    </div>
                  </section>
                  <section className={workflowStyles.advancedGroup} aria-label="Denoise run files options">
                    <div className={workflowStyles.groupTitle}>Run files</div>
                    <div className={workflowStyles.controlGrid}>
                      <Checkbox
                        label="Delete preprocessed dataset at the end"
                        explanation="Once every output is written, delete the data prepared for this run (fastfib/<first output>/denoise/dataset); it is not used again and takes much disk space."
                        checked={deleteDataset}
                        disabled={runBusy}
                        onChange={(event) => {
                          setDeleteDataset(event.target.checked);
                          setRunError(null);
                        }}
                      />
                    </div>
                  </section>
                </div>
              </AdvancedOptions>
            </Panel>
          ) : null}

          {validation.data.valid ? (
            <ActionBar align="center">
              <Button variant="primary" busy={runBusy} onClick={submitDenoise}>
                Run
              </Button>
            </ActionBar>
          ) : null}
          {runError ? (
            <Alert tone="danger" role="alert">
              {runError}
            </Alert>
          ) : null}
          {queue.message ? (
            <Alert tone="success" role="status">
              {queue.message}
            </Alert>
          ) : null}
        </>
      ) : null}

      <OverwriteDialog
        open={queue.conflicts !== null}
        paths={(queue.conflicts ?? []).map((conflict) => `${conflict.outputName} — ${conflict.outputDir}`)}
        busy={runBusy}
        onCancel={queue.cancelOverwrite}
        onConfirm={queue.confirmOverwrite}
      />

      <ServerDirectoryPicker
        open={pickerOpenFor !== null}
        title={pickerTitle}
        initialPath={pickerInitialPath}
        selectionMode={pickerOpenFor?.kind === "checkpoint" ? "file" : "directory"}
        onClose={() => setPickerOpenFor(null)}
        onSelect={(path) => {
          if (!pickerOpenFor) return;
          if (pickerOpenFor.kind === "checkpoint") {
            setCheckpointPath(path);
            setRunError(null);
          } else {
            detectorSets.setPath(pickerOpenFor.pairId, pickerOpenFor.role, path);
          }
          setPickerOpenFor(null);
        }}
      />

      <ServerDirectoryPicker
        open={saveDirPickerOpen}
        title="Choose the save directory"
        initialPath={effectiveSaveDir}
        onClose={() => setSaveDirPickerOpen(false)}
        onSelect={(path) => {
          setSaveDir(path);
          setRunError(null);
          setSaveDirPickerOpen(false);
        }}
      />
    </Page>
  );
}
