import { useEffect, useId, useMemo, useRef, useState } from "react";

import { inspectDenoiseCheckpoint, validateDenoiseDatasets } from "../api/denoise";
import type { DenoiseCheckpointInfo, DenoiseDimension, ValidateDenoiseDatasetsResponse } from "../api/denoise";
import { getPretrainDefaults, startPretrainJob } from "../api/pretrain";
import type { PretrainConflict, PretrainSettings, StartPretrainPayload } from "../api/pretrain";
import GpuSelection, { parseGpuInput, useGpuInput } from "../components/GpuSelection";
import ServerDirectoryPicker from "../components/ServerDirectoryPicker";
import { axisNames, emptyAxes, parseAxes } from "../lib/axes";
import { isSafeSaveToName, parentPath, quotedName, resolvedPath } from "../lib/paths";
import { AdvancedOptions } from "../patterns/AdvancedOptions";
import { DETECTOR_LABELS, DetectorSetsInput } from "../patterns/DatasetSelection";
import type { DetectorRole } from "../patterns/DatasetSelection";
import { OutputDirectory, OutputMap } from "../patterns/OutputSettings";
import { OverwriteDialog } from "../patterns/OverwriteDialog";
import { ValidationSummary } from "../patterns/ValidationSummary";
import { useDetectorSets, useQueuedSubmit, useSaveDirectory, useValidation } from "../patterns/workflowState";
import workflowStyles from "../patterns/Workflow.module.css";
import { Button } from "../ui/Button";
import { Checkbox, Field, NumberInput, SegmentedControl, TextInput } from "../ui/Controls";
import { Alert } from "../ui/Feedback";
import { ActionBar, Page, Panel, Section } from "../ui/Layout";
import {
  changedAdvancedSettings,
  defaultModelName,
  formFromSettings,
  MIN_STAGE_STEPS,
  toSettings,
  withDefaultAdvanced,
} from "./pretrain/settings";
import type { PretrainForm } from "./pretrain/settings";

type ListKind = "training" | "validation";
type PickerTarget = { kind: "dataset"; list: ListKind; setId: string; role: DetectorRole } | { kind: "base" };

const SIGMA_HINT = "Suggested: 6 for 1 nm data, 2 for 5 nm; scale between them for other pixel sizes.";
const AXES = ["Z", "Y", "X"] as const;

function setTitle(kind: ListKind) {
  const name = kind === "training" ? "Training set" : "Validation set";
  return (index: number, count: number) => (count > 1 ? `${name} ${index + 1}` : name);
}

export default function PretrainPage() {
  const baseNoteId = useId();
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
  const lists = {
    training: useDetectorSets("training", 1, resetValidation),
    validation: useDetectorSets("validation", 0, resetValidation, 0),
  };
  const trainingSets = lists.training.sets;
  const validationSets = lists.validation.sets;
  const [pickerOpenFor, setPickerOpenFor] = useState<PickerTarget | null>(null);

  const [dimension, setDimension] = useState<DenoiseDimension>("3d");
  // The packaged recipe of each 2D/3D, loaded once each.
  const [defaults, setDefaults] = useState<Partial<Record<DenoiseDimension, PretrainSettings>>>({});
  const defaultsRef = useRef(defaults);
  defaultsRef.current = defaults;
  const [defaultsError, setDefaultsError] = useState<string | null>(null);
  const [form, setForm] = useState<PretrainForm | null>(null);
  const [base, setBase] = useState(true);
  const [deblur, setDeblur] = useState(true);
  // sigma_max per axis (Z, Y, X; Y, X in 2D); empty: there is no default.
  const [sigmaMax, setSigmaMax] = useState<string[]>(() => emptyAxes("3d"));
  const [baseCheckpoint, setBaseCheckpoint] = useState("");
  const [baseInfo, setBaseInfo] = useState<{
    loading: boolean;
    error: string | null;
    data: DenoiseCheckpointInfo | null;
  }>({ loading: false, error: null, data: null });
  const gpus = useGpuInput();
  const [saveDirPickerOpen, setSaveDirPickerOpen] = useState(false);
  // The model folder follows the dimension until the user edits it.
  const [modelName, setModelName] = useState<string | null>(null);
  const queue = useQueuedSubmit<StartPretrainPayload, PretrainConflict>(startPretrainJob, () => "Pretrain job queued.");
  const runBusy = queue.busy;
  const runError = queue.error;
  const setRunError = queue.setError;

  const validationPassed = Boolean(validation.data?.valid);
  const trainingCount = trainingSets.length;
  const effectiveModelName = modelName ?? defaultModelName(dimension);
  const defaultForm = defaults[dimension] ? formFromSettings(defaults[dimension] as PretrainSettings) : null;
  const deblurOnly = deblur && !base;
  const gpuIndices = useMemo(() => parseGpuInput(gpus.value), [gpus.value]);
  const { saveDir: effectiveSaveDir, setSaveDir } = useSaveDirectory(
    validation.data,
    validation.data?.valid
      ? validation.data.pairs.flatMap((pair) =>
          [pair.primary, pair.secondary].flatMap((item) => (item ? [resolvedPath(item)] : [])),
        )
      : null,
  );

  // The recipe of the chosen 2D/3D; changing the dimension puts its recipe in place.
  useEffect(() => {
    const loaded = defaultsRef.current[dimension];
    if (loaded) {
      setDefaultsError(null);
      setForm(formFromSettings(loaded));
      return;
    }
    setForm(null);
    setDefaultsError(null);
    const controller = new AbortController();
    getPretrainDefaults(dimension, { signal: controller.signal })
      .then((settings) => {
        if (controller.signal.aborted) return;
        setDefaults((prev) => ({ ...prev, [dimension]: settings }));
        setDefaultsError(null);
        setForm(formFromSettings(settings));
      })
      .catch((error) => {
        if (controller.signal.aborted) return;
        setDefaultsError(error instanceof Error ? error.message : "Unknown error");
      });
    return () => controller.abort();
  }, [dimension]);

  // Deblur alone needs a base model: read what the chosen file is as soon as its path settles.
  useEffect(() => {
    const path = baseCheckpoint.trim();
    if (!deblurOnly || !path) {
      setBaseInfo({ loading: false, error: null, data: null });
      return;
    }
    const controller = new AbortController();
    setBaseInfo({ loading: true, error: null, data: null });
    const timer = window.setTimeout(async () => {
      try {
        const data = await inspectDenoiseCheckpoint(path, { signal: controller.signal });
        setBaseInfo({ loading: false, error: null, data });
      } catch (error) {
        if (controller.signal.aborted) return;
        setBaseInfo({ loading: false, error: error instanceof Error ? error.message : "Unknown error", data: null });
      }
    }, 400);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [baseCheckpoint, deblurOnly]);

  const baseProblem = !deblurOnly
    ? null
    : !baseCheckpoint.trim()
      ? "Choose the base model the deblur model is trained on."
      : baseInfo.loading
        ? "Reading the base model…"
        : baseInfo.error
          ? baseInfo.error
          : baseInfo.data?.kind === "deblur"
            ? "This is a deblur model; choose a base model."
            : baseInfo.data && baseInfo.data.dimension !== dimension
              ? `This is a ${baseInfo.data.dimension.toUpperCase()} model; the training is ${dimension.toUpperCase()}.`
              : null;
  const sigmaValue = parseAxes(sigmaMax, "deblur sigma_max");
  const settingsResult = form ? toSettings(form, { dimension, base, deblur }) : null;
  // Why Run cannot start yet; shown when Run is clicked.
  const runBlockedReason = !form
    ? (defaultsError ?? "Loading the default settings…")
    : !base && !deblur
      ? "Choose Base, Deblur or both."
      : deblur && typeof sigmaValue === "string"
        ? sigmaValue
        : baseProblem
          ? baseProblem
          : settingsResult && "error" in settingsResult
            ? settingsResult.error
            : typeof gpuIndices === "string"
              ? gpuIndices
              : !effectiveSaveDir.trim()
                ? "Choose a save directory."
                : !isSafeSaveToName(effectiveModelName.trim())
                  ? `Invalid model folder name: ${quotedName(effectiveModelName)}.`
                  : null;

  const listOf = (kind: ListKind) => lists[kind].sets;

  const runValidation = async () => {
    // Pretraining learns from the pair of detectors: every set needs both.
    for (const kind of ["training", "validation"] as const) {
      const sets = listOf(kind);
      const missing = sets.findIndex((set) => !set.primaryPath?.trim() || !set.secondaryPath?.trim());
      if (missing >= 0) {
        failValidation(`Choose both detector directories of ${setTitle(kind)(missing, sets.length).toLowerCase()}.`);
        return;
      }
    }
    await runValidationRequest(
      (signal) =>
        validateDenoiseDatasets(
          [...trainingSets, ...validationSets].map((set) => ({
            primaryDir: set.primaryPath?.trim() ?? "",
            secondaryDir: set.secondaryPath?.trim() ?? "",
          })),
          { signal },
        ),
      () => {
        setPickerOpenFor(null);
        void gpus.refresh();
      },
    );
  };

  const updateForm = (changes: Partial<PretrainForm>) => {
    setForm((prev) => (prev ? { ...prev, ...changes } : prev));
    setRunError(null);
  };

  const submit = () => {
    setRunError(null);
    if (
      runBlockedReason ||
      !validation.data?.valid ||
      !settingsResult ||
      !("settings" in settingsResult) ||
      typeof gpuIndices === "string"
    ) {
      setRunError(runBlockedReason ?? "Validate the sets first.");
      return;
    }
    const sets = validation.data.pairs.map((pair) => ({
      primaryDir: resolvedPath(pair.primary),
      secondaryDir: resolvedPath(pair.secondary),
    }));
    void queue.submit({
      saveDir: effectiveSaveDir.trim(),
      modelName: effectiveModelName.trim(),
      trainingSets: sets.slice(0, trainingCount),
      validationSets: sets.slice(trainingCount),
      dimension,
      base,
      deblur,
      baseCheckpoint: deblurOnly ? baseCheckpoint.trim() : undefined,
      sigmaMax: deblur && typeof sigmaValue !== "string" ? sigmaValue : undefined,
      settings: settingsResult.settings,
      gpuIndices,
      overwrite: false,
    });
  };

  const changedSettings = form && defaultForm ? changedAdvancedSettings(form, defaultForm) : 0;
  const pickerSet =
    pickerOpenFor?.kind === "dataset" ? listOf(pickerOpenFor.list).find((set) => set.id === pickerOpenFor.setId) : null;

  const numberField = (
    label: string,
    key: keyof PretrainForm,
    explanation: string,
    options: { min?: number; step?: string; disabled?: boolean } = {},
  ) => (
    <Field label={label} explanation={explanation}>
      <NumberInput
        min={options.min}
        step={options.step}
        value={form ? String(form[key]) : ""}
        disabled={runBusy || !form || options.disabled}
        onChange={(event) => updateForm({ [key]: event.target.value } as Partial<PretrainForm>)}
      />
    </Field>
  );

  const tripleFields = (key: "patch" | "overlap", label: string, explanation: string, min: number) =>
    AXES.map((axis, idx) => (
      <Field key={`${key}-${axis}`} label={`${label} ${axis}`} explanation={explanation}>
        <NumberInput
          min={min}
          value={form ? form[key][idx] : ""}
          // A 2D model works on single planes: its Z patch is 1 and its Z overlap 0.
          disabled={runBusy || !form || (dimension === "2d" && idx === 0)}
          onChange={(event) => {
            if (!form) return;
            const next = [...form[key]] as [string, string, string];
            next[idx] = event.target.value;
            updateForm({ [key]: next } as Partial<PretrainForm>);
          }}
        />
      </Field>
    ));

  return (
    <Page
      title="Pretrain"
      actions={
        validationPassed ? (
          <Button variant="secondary" disabled={runBusy} onClick={resetValidation}>
            Return
          </Button>
        ) : undefined
      }
    >
      {!validationPassed ? (
        <>
          <Section title="Training sets">
            <DetectorSetsInput
              sets={trainingSets}
              secondaryRequired
              setTitle={setTitle("training")}
              addLabel="Add training set"
              explanations={{
                primary: "The detector stack the model takes as input.",
                secondary: "Its synchronized detector stack, which the model learns from.",
              }}
              onChoose={(setId, role) => setPickerOpenFor({ kind: "dataset", list: "training", setId, role })}
              onClear={lists.training.clear}
              onRemove={lists.training.remove}
              onAdd={lists.training.add}
            />
          </Section>
          <Section title="Validation sets (optional)">
            <DetectorSetsInput
              sets={validationSets}
              secondaryRequired
              minSets={0}
              setTitle={setTitle("validation")}
              addLabel="Add validation set"
              explanations={{
                primary: "The input detector stack of a set held out to measure the model during training.",
                secondary: "Its synchronized detector stack.",
              }}
              onChoose={(setId, role) => setPickerOpenFor({ kind: "dataset", list: "validation", setId, role })}
              onClear={lists.validation.clear}
              onRemove={lists.validation.remove}
              onAdd={lists.validation.add}
            />
          </Section>
          {/* One check for both lists, below them. */}
          <ActionBar align="center">
            <Button variant="primary" busy={validation.loading} onClick={() => void runValidation()}>
              Validate
            </Button>
          </ActionBar>
        </>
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
            title="Training and validation sets"
            defaultCollapsed={validation.data.valid}
            reasons={validation.data.reasons}
            items={validation.data.pairs.map((pair, idx) => {
              const kind: ListKind = idx < trainingCount ? "training" : "validation";
              const position = kind === "training" ? idx : idx - trainingCount;
              const count = kind === "training" ? trainingCount : validation.data!.pairs.length - trainingCount;
              return {
                key: String(pair.index),
                title: setTitle(kind)(position, count),
                valid: pair.valid,
                paths: [
                  `${DETECTOR_LABELS.primary}: ${resolvedPath(pair.primary)}`,
                  `${DETECTOR_LABELS.secondary}: ${resolvedPath(pair.secondary)}`,
                ],
                reasons: [...pair.reasons, ...pair.datasets.flatMap((item) => item.reasons)],
              };
            })}
          />

          {validation.data.valid ? (
            <Panel title="Pretraining workflow" aria-label="Pretrain options">
              <div className={workflowStyles.settingRow} aria-label="Model dimensionality">
                <div className={workflowStyles.subheading}>Model</div>
                <SegmentedControl
                  value={dimension}
                  label="Model dimensionality"
                  onChange={(next: DenoiseDimension) => {
                    setDimension(next);
                    // 2D deblur models have not worked: Deblur starts off for 2D and on for 3D.
                    setDeblur(next === "3d");
                    setSigmaMax(emptyAxes(next));
                    setRunError(null);
                  }}
                  options={[
                    {
                      value: "2d",
                      label: "2D",
                      explanation: "A model that works on each XY plane on its own.",
                      disabled: runBusy,
                    },
                    {
                      value: "3d",
                      label: "3D",
                      explanation: "A model that works on neighbouring planes together as a volume.",
                      disabled: runBusy,
                    },
                  ]}
                />
              </div>

              <div className={workflowStyles.settingRow} aria-label="Stages">
                <div className={workflowStyles.subheading}>Stages</div>
                <Checkbox
                  label="Base"
                  explanation="Train the base denoiser."
                  checked={base}
                  disabled={runBusy}
                  onChange={(event) => {
                    setBase(event.target.checked);
                    setRunError(null);
                  }}
                />
                <Checkbox
                  label="Deblur"
                  explanation="Train the deblur model on top of the base denoiser (this run's, or an existing one)."
                  checked={deblur}
                  disabled={runBusy}
                  onChange={(event) => {
                    setDeblur(event.target.checked);
                    setRunError(null);
                  }}
                />
                {dimension === "2d" && deblur ? (
                  <span className={workflowStyles.rowWarning} role="status">
                    2D deblur models have not given good results in our tests. Train one at your own risk.
                  </span>
                ) : null}
                {!base && !deblur ? <span className={workflowStyles.rowNote}>Choose Base, Deblur or both.</span> : null}
              </div>

              {deblurOnly ? (
                <div className={workflowStyles.settingRow} aria-label="Base model">
                  <div className={workflowStyles.subheading}>Base model</div>
                  <Button variant="secondary" disabled={runBusy} onClick={() => setPickerOpenFor({ kind: "base" })}>
                    Choose .pt file
                  </Button>
                  <TextInput
                    mono
                    aria-label="Base model path"
                    aria-describedby={baseNoteId}
                    aria-invalid={baseInfo.error ? true : undefined}
                    className={workflowStyles.checkpointPath}
                    value={baseCheckpoint}
                    disabled={runBusy}
                    placeholder="/path/to/train/last.pt"
                    onChange={(event) => {
                      setBaseCheckpoint(event.target.value);
                      setRunError(null);
                    }}
                  />
                  <span
                    id={baseNoteId}
                    className={workflowStyles.rowNote}
                    role={
                      baseInfo.error || (baseProblem && baseCheckpoint.trim() && !baseInfo.loading) ? "alert" : "status"
                    }
                  >
                    {/* Without a path, the reason is shown next to Run only. */}
                    {baseCheckpoint.trim()
                      ? (baseProblem ??
                        (baseInfo.data ? `${baseInfo.data.dimension.toUpperCase()} · base model` : null))
                      : null}
                  </span>
                </div>
              ) : null}

              <div className={workflowStyles.settingRow} aria-label="Deblur sigma_max">
                <div className={workflowStyles.subheading}>Deblur</div>
                <span className={workflowStyles.axisLabel}>sigma_max (px)</span>
                {axisNames(dimension).map((axis, idx) => (
                  <Field
                    key={axis}
                    inline
                    label={axis}
                    explanation={`The largest blur along ${axis}, in pixels, the deblur model learns to undo (0: none along ${axis}). Required when Deblur is trained.`}
                    className={workflowStyles.axisField}
                  >
                    <NumberInput
                      aria-label={`Deblur sigma_max ${axis} (px)`}
                      min={0}
                      step="any"
                      value={sigmaMax[idx] ?? ""}
                      disabled={runBusy || !deblur}
                      onChange={(event) => {
                        setSigmaMax(sigmaMax.map((value, i) => (i === idx ? event.target.value : value)));
                        setRunError(null);
                      }}
                    />
                  </Field>
                ))}
                <span className={workflowStyles.rowNote}>{SIGMA_HINT}</span>
              </div>

              <div className={workflowStyles.settingRow} aria-label="Steps">
                <div className={workflowStyles.subheading}>Steps</div>
                <Field
                  inline
                  label="Base steps"
                  explanation="Training steps of the base denoiser."
                  className={workflowStyles.quantileField}
                >
                  <NumberInput
                    min={MIN_STAGE_STEPS}
                    value={form?.baseSteps ?? ""}
                    disabled={runBusy || !form || !base}
                    onChange={(event) => updateForm({ baseSteps: event.target.value })}
                  />
                </Field>
                <Field
                  inline
                  label="Deblur steps"
                  explanation="Training steps of the deblur model."
                  className={workflowStyles.quantileField}
                >
                  <NumberInput
                    min={MIN_STAGE_STEPS}
                    value={form?.deblurSteps ?? ""}
                    disabled={runBusy || !form || !deblur}
                    onChange={(event) => updateForm({ deblurSteps: event.target.value })}
                  />
                </Field>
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
                jobLabel="pretrain job"
                label="Pretrain GPU selection"
              />

              <OutputDirectory
                value={effectiveSaveDir}
                disabled={runBusy}
                onChoose={() => setSaveDirPickerOpen(true)}
              />
              <OutputMap
                rows={[
                  {
                    key: "model",
                    source: "the trained model",
                    value: effectiveModelName,
                    label: "Model folder",
                    explanation:
                      "The run's folder: its prepared data, the base model (train/last.pt) and the deblur model (train_deblur/last.pt).",
                    disabled: runBusy,
                    onChange: (value: string) => {
                      setModelName(value);
                      setRunError(null);
                    },
                  },
                ]}
              />

              <AdvancedOptions
                isDefault={changedSettings === 0}
                onRestoreDefaults={() => {
                  if (form && defaultForm) {
                    setForm(withDefaultAdvanced(form, defaultForm));
                    setRunError(null);
                  }
                }}
                disabled={runBusy || !form}
              >
                {changedSettings > 0 ? (
                  <Alert tone="warning">
                    {`${changedSettings} setting${changedSettings === 1 ? " differs" : "s differ"} from the FastFIB recipe.`}
                  </Alert>
                ) : null}
                <div className={workflowStyles.advancedGroups}>
                  <section className={workflowStyles.advancedGroup} aria-label="Training options">
                    <div className={workflowStyles.groupTitle}>Training</div>
                    <div className={workflowStyles.controlGrid}>
                      {numberField(
                        "Learning rate",
                        "learningRate",
                        "Base learning rate of both stages (Muon). The rate applied at the peak is this value × number of GPUs × batch size / 256.",
                        { min: 0, step: "any" },
                      )}
                      {numberField(
                        "Warmup steps",
                        "warmupSteps",
                        "Steps over which the learning rate rises to its peak.",
                        { min: 0 },
                      )}
                      {numberField(
                        "Base batch size",
                        "baseBatch",
                        "Samples per step on each GPU while training the base denoiser.",
                        { min: 1, disabled: !base },
                      )}
                      {numberField(
                        "Deblur batch size",
                        "deblurBatch",
                        "Samples per step on each GPU while training the deblur model.",
                        { min: 1, disabled: !deblur },
                      )}
                      {numberField(
                        "Save interval",
                        "saveInterval",
                        "Steps between saved checkpoints; validation runs at the same interval. A resumed run continues from the last save.",
                        { min: 1 },
                      )}
                      <Checkbox
                        label="Use torch.compile"
                        explanation="Compile model operations for faster training; startup takes longer."
                        checked={form?.compile ?? true}
                        disabled={runBusy || !form}
                        onChange={(event) => updateForm({ compile: event.target.checked })}
                      />
                      <Checkbox
                        label="Mixed precision"
                        explanation="Train in 16-bit floating point where safe: faster and lighter on GPU memory."
                        checked={form?.mixedPrecision ?? true}
                        disabled={runBusy || !form}
                        onChange={(event) => updateForm({ mixedPrecision: event.target.checked })}
                      />
                    </div>
                  </section>
                  <section className={workflowStyles.advancedGroup} aria-label="Patch options">
                    <div className={workflowStyles.groupTitle}>Patches</div>
                    <div className={workflowStyles.controlGrid}>
                      {tripleFields("patch", "Patch", "Size of the training patches, in pixels.", 1)}
                      {tripleFields("overlap", "Overlap", "Overlap of neighbouring patches, in pixels.", 0)}
                    </div>
                  </section>
                  <section className={workflowStyles.advancedGroup} aria-label="Network options">
                    <div className={workflowStyles.groupTitle}>Network</div>
                    <div className={workflowStyles.controlGrid}>
                      {numberField(
                        "Hidden channels",
                        "hidden",
                        "Channels of the network's first level; each deeper level doubles them.",
                        { min: 1, disabled: !base },
                      )}
                      {numberField("Depth", "depth", "Levels of the network.", { min: 1, disabled: !base })}
                      {numberField("Kernel size", "kernel", "Size of the convolution kernels.", {
                        min: 1,
                        disabled: !base,
                      })}
                    </div>
                  </section>
                  <section className={workflowStyles.advancedGroup} aria-label="Deblur loss options">
                    <div className={workflowStyles.groupTitle}>Deblur loss</div>
                    <div className={workflowStyles.controlGrid}>
                      {numberField(
                        "Anchor weight",
                        "anchor",
                        "Weight of the comparison of the re-blurred deblur output with the base output.",
                        { min: 0, step: "any", disabled: !deblur },
                      )}
                      {numberField(
                        "Zero-consistency weight",
                        "zeroConsistency",
                        "Weight of the rule that at zero blur the deblur output matches the base output.",
                        { min: 0, step: "any", disabled: !deblur },
                      )}
                      {numberField(
                        "Sigma ramp steps",
                        "sigmaRamp",
                        "Steps over which the training blur grows to sigma_max.",
                        { min: 0, disabled: !deblur },
                      )}
                    </div>
                  </section>
                </div>
              </AdvancedOptions>
            </Panel>
          ) : null}

          {validation.data.valid ? (
            <ActionBar align="center">
              <Button variant="primary" busy={runBusy} onClick={submit}>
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
        title={
          pickerOpenFor?.kind === "base"
            ? "Choose the base model"
            : pickerOpenFor
              ? `Choose the ${pickerOpenFor.role} detector directory`
              : "Choose directory"
        }
        initialPath={
          pickerOpenFor?.kind === "base"
            ? parentPath(baseCheckpoint)
            : pickerOpenFor?.kind === "dataset"
              ? pickerOpenFor.role === "primary"
                ? (pickerSet?.primaryPath ?? null)
                : (pickerSet?.secondaryPath ?? null)
              : null
        }
        selectionMode={pickerOpenFor?.kind === "base" ? "file" : "directory"}
        onClose={() => setPickerOpenFor(null)}
        onSelect={(path) => {
          if (!pickerOpenFor) return;
          if (pickerOpenFor.kind === "base") {
            setBaseCheckpoint(path);
            setRunError(null);
          } else lists[pickerOpenFor.list].setPath(pickerOpenFor.setId, pickerOpenFor.role, path);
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
