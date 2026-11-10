import { useState } from "react";

import { fetchAlignSettings, startAlignJob, validateAlignDatasets } from "../api/align";
import type { AlignConflict, AlignSetting, ValidateAlignDatasetsResponse } from "../api/align";
import GpuSelection, { parseGpuInput, useGpuInput } from "../components/GpuSelection";
import ServerDirectoryPicker from "../components/ServerDirectoryPicker";
import { DETECTOR_LABELS, DetectorSetsInput, detectorSetTitle } from "../patterns/DatasetSelection";
import type { DetectorRole } from "../patterns/DatasetSelection";
import { OutputDirectory, OutputMap } from "../patterns/OutputSettings";
import { OverwriteDialog } from "../patterns/OverwriteDialog";
import { ValidationSummary } from "../patterns/ValidationSummary";
import { useDetectorSets, useQueuedSubmit, useSaveDirectory, useValidation } from "../patterns/workflowState";
import { Button } from "../ui/Button";
import { Alert } from "../ui/Feedback";
import { ActionBar, Page, Panel } from "../ui/Layout";
import { formatXyz } from "../lib/format";
import { isSafeSaveToName, pathBasename, resolvedPath, uniqueName } from "../lib/paths";
import AlignSettings, {
  DEFAULT_ALIGN_FORM,
  AlignRunOptions,
  AlignSavedData,
  parseAlignSettings,
} from "./align/AlignSettings";
import type { AlignForm } from "./align/AlignSettings";

type PickerTarget = { pairId: string; role: DetectorRole };
type AlignPayload = Parameters<typeof startAlignJob>[0];

function defaultOutputNames(validation: ValidateAlignDatasetsResponse, metadataOutputName: string) {
  const seen = new Set<string>([metadataOutputName]);
  const primary: string[] = [];
  const secondary: string[] = [];
  for (const [idx, pair] of validation.pairs.entries()) {
    const primaryBase = pathBasename(resolvedPath(pair.primary)) || `source_${idx + 1}`;
    const secondaryBase = pathBasename(resolvedPath(pair.secondary)) || `detector_${idx + 1}`;
    primary.push(uniqueName(`${primaryBase}_aligned`, seen));
    secondary.push(pair.secondary ? uniqueName(`${secondaryBase}_aligned`, seen) : "");
  }
  return { primary, secondary };
}

function parseNumber(
  value: string,
  label: string,
  setError: (message: string) => void,
  minimum?: number,
  maximum?: number,
  minimumExclusive = false,
): number | null {
  const parsed = Number(value);
  const belowMinimum = minimum !== undefined && (minimumExclusive ? parsed <= minimum : parsed < minimum);
  if (!Number.isFinite(parsed) || belowMinimum || (maximum !== undefined && parsed > maximum)) {
    const range =
      minimum !== undefined || maximum !== undefined
        ? ` in ${minimumExclusive ? "(" : "["}${minimum ?? "-∞"}, ${maximum ?? "∞"}]`
        : "";
    setError(`${label} must be a finite number${range}.`);
    return null;
  }
  return parsed;
}

export default function AlignPage() {
  const {
    validation,
    run: runValidationRequest,
    fail: failValidation,
    reset: resetValidationState,
  } = useValidation<ValidateAlignDatasetsResponse>();
  const resetValidation = () => {
    resetValidationState();
    queue.setError(null);
  };
  const detectorSets = useDetectorSets("pair", 1, resetValidation);
  const pairs = detectorSets.sets;
  const [pickerTarget, setPickerTarget] = useState<PickerTarget | null>(null);
  const [saveDirPickerOpen, setSaveDirPickerOpen] = useState(false);

  const [alignForm, setAlignForm] = useState<AlignForm>(DEFAULT_ALIGN_FORM);
  const [settingsSpec, setSettingsSpec] = useState<{
    loading: boolean;
    error: string | null;
    data: AlignSetting[] | null;
  }>({ loading: false, error: null, data: null });
  const gpus = useGpuInput();
  const [metadataOutputName, setMetadataOutputName] = useState("fastfib");
  const [primaryOutputNames, setPrimaryOutputNames] = useState<string[]>([]);
  const [secondaryOutputNames, setSecondaryOutputNames] = useState<string[]>([]);
  const queue = useQueuedSubmit<AlignPayload, AlignConflict, string[]>(startAlignJob, (jobIds) =>
    jobIds.length > 1 ? `${jobIds.length} Align jobs queued, one per detector set.` : "Align job queued.",
  );
  const runBusy = queue.busy;
  const runError = queue.error;
  const setRunError = queue.setError;

  const validationPassed = Boolean(validation.data?.valid);
  // A valid run has a secondary detector in every set or in none.
  const paired = Boolean(validation.data?.pairs.every((pair) => pair.secondary));
  const inputBits = (validation.data?.pairs ?? []).map((pair) => (pair.primary?.dtype === "uint16" ? 16 : 8) as 8 | 16);
  // Outputs go next to the inputs unless a save directory is chosen for this validated set.
  const { saveDir: effectiveSaveDir, setSaveDir } = useSaveDirectory(
    validation.data,
    validation.data?.valid
      ? validation.data.pairs.flatMap((pair) => [
          resolvedPath(pair.primary),
          ...(pair.secondary ? [resolvedPath(pair.secondary)] : []),
        ])
      : null,
  );
  const pickerPair = pickerTarget ? (pairs.find((pair) => pair.id === pickerTarget.pairId) ?? null) : null;
  const pickerInitialPath = pickerTarget?.role === "primary" ? pickerPair?.primaryPath : pickerPair?.secondaryPath;

  const updateAlignForm = (next: Partial<AlignForm>) => {
    setAlignForm((prev) => ({ ...prev, ...next }));
    setRunError(null);
  };

  const loadSettingsSpec = async () => {
    if (settingsSpec.data || settingsSpec.loading) return;
    setSettingsSpec({ loading: true, error: null, data: null });
    try {
      setSettingsSpec({ loading: false, error: null, data: await fetchAlignSettings() });
    } catch (error) {
      setSettingsSpec({ loading: false, error: error instanceof Error ? error.message : "Unknown error", data: null });
    }
  };

  const clearPair = (pairId: string) => {
    detectorSets.clear(pairId);
    setPickerTarget((target) => (target?.pairId === pairId ? null : target));
  };

  const runValidation = async () => {
    const missing = pairs.findIndex((pair) => !pair.primaryPath?.trim());
    if (missing >= 0) {
      failValidation(`Choose the primary detector directory for set ${missing + 1}.`);
      return;
    }
    await runValidationRequest(
      (signal) =>
        validateAlignDatasets(
          pairs.map((pair) => ({
            primaryDir: pair.primaryPath?.trim() ?? "",
            secondaryDir: pair.secondaryPath?.trim() || undefined,
          })),
          { signal },
        ),
      (data) => {
        setPickerTarget(null);
        if (data.valid) {
          const defaults = defaultOutputNames(data, metadataOutputName.trim() || "fastfib");
          setPrimaryOutputNames(defaults.primary);
          setSecondaryOutputNames(defaults.secondary);
          if (!data.pairs.every((pair) => pair.secondary) && alignForm.alignWith === "secondary")
            setAlignForm((prev) => ({ ...prev, alignWith: "both" }));
          void gpus.refresh();
          void loadSettingsSpec();
        }
      },
    );
  };

  const buildPayload = (): AlignPayload | null => {
    if (!validation.data?.valid) return null;
    const targetDir = effectiveSaveDir.trim();
    const metadataName = metadataOutputName.trim();
    if (!targetDir) {
      setRunError("Choose a save directory.");
      return null;
    }
    if (!isSafeSaveToName(metadataName)) {
      setRunError(`Invalid metadata folder name: ${metadataName ? JSON.stringify(metadataName) : "empty"}.`);
      return null;
    }
    const form = alignForm;
    const xyNm = parseNumber(form.xyNm, "XY pixel size", setRunError, 0, undefined, true);
    if (xyNm === null) return null;
    const thickness =
      form.onZ && form.zNm.trim() ? parseNumber(form.zNm, "Z step", setRunError, 0, undefined, true) : null;
    if (form.onZ && form.zNm.trim() && thickness === null) return null;
    const gpuIndices = parseGpuInput(gpus.value);
    if (typeof gpuIndices === "string") {
      setRunError(gpuIndices);
      return null;
    }
    // The window quantiles are shown, and used, only for 16-bit input.
    const quantileSource = inputBits.includes(16) ? form : DEFAULT_ALIGN_FORM;
    const windowLower = Number(quantileSource.windowLower.trim());
    const windowUpper = Number(quantileSource.windowUpper.trim());
    if (!(
      Number.isFinite(windowLower) &&
      Number.isFinite(windowUpper) &&
      0 <= windowLower &&
      windowLower < windowUpper &&
      windowUpper <= 1
    )) {
      setRunError("Lower and upper quantile must satisfy 0 ≤ lower < upper ≤ 1.");
      return null;
    }
    if (!settingsSpec.data) {
      setRunError(settingsSpec.error ?? "The alignment settings are still loading.");
      return null;
    }
    const parsed = parseAlignSettings(form, settingsSpec.data);
    if ("error" in parsed) {
      setRunError(parsed.error);
      return null;
    }
    const seen = new Set<string>([metadataName]);
    const runPairs: AlignPayload["pairs"] = [];
    for (const [idx, validatedPair] of validation.data.pairs.entries()) {
      const names: Record<"primary" | "secondary", string | undefined> = { primary: undefined, secondary: undefined };
      // Every detector of the set is saved.
      for (const role of ["primary", "secondary"] as const) {
        if (role === "secondary" && !validatedPair.secondary) continue;
        const name = (role === "primary" ? primaryOutputNames[idx] : secondaryOutputNames[idx])?.trim() ?? "";
        if (!isSafeSaveToName(name)) {
          setRunError(`Invalid output folder for set ${idx + 1}: ${name ? JSON.stringify(name) : "empty"}.`);
          return null;
        }
        if (seen.has(name)) {
          setRunError(`Duplicate output folder name: ${JSON.stringify(name)}.`);
          return null;
        }
        seen.add(name);
        names[role] = name;
      }
      runPairs.push({
        primaryDir: resolvedPath(validatedPair.primary),
        secondaryDir: validatedPair.secondary ? resolvedPath(validatedPair.secondary) : undefined,
        primaryOutputName: names.primary,
        secondaryOutputName: names.secondary,
      });
    }
    return {
      saveDir: targetDir,
      metadataOutputName: metadataName,
      pairs: runPairs,
      options: {
        xyNm,
        zNm: thickness,
        // "On XY" is the whole correction within slices: deformations, their fine fit and the band correction.
        deformations: form.onXy,
        fineFit: form.onXy && form.fineFit,
        bandCorrection: form.onXy && form.bandCorrection,
        even: form.onZ,
        compress: form.compress,
        outputBits: form.outputBits === "keep" ? "keep" : (Number(form.outputBits) as 8 | 16),
        windowQuantiles: [windowLower, windowUpper],
        alignWith: form.alignWith,
        multiSeparation: form.multiSeparation,
        removeLean: form.removeLean,
        keepClipped: form.keepClipped,
        gpuIndices,
        settings: parsed.settings,
      },
      overwrite: false,
    };
  };

  const submitAlign = () => {
    setRunError(null);
    const payload = buildPayload();
    if (payload) void queue.submit(payload);
  };

  return (
    <Page
      title="Align"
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
            primary: "Choose the detector stack whose motion will be estimated.",
            secondary:
              "Optionally choose the matching stack of a second detector. It is aligned with the primary (see “Align using”) and saved the same way.",
          }}
          onChoose={(pairId, role) => setPickerTarget({ pairId, role })}
          onClear={clearPair}
          onRemove={detectorSets.remove}
          onAdd={detectorSets.add}
          validating={validation.loading}
          onValidate={() => void runValidation()}
        />
      ) : null}

      {validation.error ? (
        <Alert tone="danger" role="alert">
          {validation.error}
        </Alert>
      ) : null}

      {validation.data ? (
        <ValidationSummary
          valid={validation.data.valid}
          title="Sets of paired detectors"
          reasons={validation.data.reasons}
          items={validation.data.pairs.map((pair, idx, all) => ({
            key: String(pair.index),
            title: detectorSetTitle(idx, all.length),
            valid: pair.valid,
            paths: [
              `${DETECTOR_LABELS.primary}: ${resolvedPath(pair.primary) || pairs[idx]?.primaryPath}`,
              ...(pair.secondary ? [`${DETECTOR_LABELS.secondary}: ${resolvedPath(pair.secondary)}`] : []),
            ],
            meta: (
              <>
                <span>XYZ {formatXyz(pair.xyzShapeExpected)}</span>
                <span>{pair.tifCountExpected ?? "Unknown"} slices</span>
              </>
            ),
            reasons: pair.reasons,
          }))}
        />
      ) : null}

      {validation.data?.valid ? (
        <Panel title="Workflow" aria-label="Alignment options">
          <AlignSettings form={alignForm} onChange={updateAlignForm} disabled={runBusy} paired={paired} />

          <GpuSelection
            status={gpus.status}
            value={gpus.value}
            onChange={(value) => {
              gpus.setValue(value);
              setRunError(null);
            }}
            onRetry={() => void gpus.refresh()}
            disabled={runBusy}
            jobLabel="alignment"
            label="Alignment GPU selection"
          />

          <OutputDirectory value={effectiveSaveDir} disabled={runBusy} onChoose={() => setSaveDirPickerOpen(true)} />

          <OutputMap
            rows={[
              {
                key: "metadata",
                source: "Alignment records, checkpoints and logs",
                value: metadataOutputName,
                label: "Metadata output folder",
                disabled: runBusy,
                onChange: setMetadataOutputName,
              },
              ...validation.data.pairs.flatMap((pair, idx) =>
                (["primary", "secondary"] as const)
                  .filter((role) => role === "primary" || pair.secondary)
                  .flatMap((role) => {
                    const primary = role === "primary";
                    const setName = primary ? setPrimaryOutputNames : setSecondaryOutputNames;
                    const input = resolvedPath(primary ? pair.primary : pair.secondary);
                    const replace = (values: string[], value: string) =>
                      values.map((current, currentIdx) => (currentIdx === idx ? value : current));
                    return [
                      {
                        key: `${role}-${pair.index}`,
                        source: `${input} aligned`,
                        value: (primary ? primaryOutputNames : secondaryOutputNames)[idx] ?? "",
                        label: `Set ${idx + 1} ${role} detector output folder`,
                        disabled: runBusy,
                        onChange: (value: string) => setName((prev) => replace(prev, value)),
                      },
                    ];
                  }),
              ),
            ]}
          />
          <AlignSavedData form={alignForm} onChange={updateAlignForm} disabled={runBusy} inputBits={inputBits} />
          <AlignRunOptions form={alignForm} onChange={updateAlignForm} disabled={runBusy} spec={settingsSpec} />

          <ActionBar align="center">
            <Button variant="primary" busy={runBusy} onClick={submitAlign}>
              Align
            </Button>
          </ActionBar>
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
        </Panel>
      ) : null}

      <OverwriteDialog
        open={queue.conflicts !== null}
        paths={(queue.conflicts ?? []).map((conflict) => `${conflict.outputName} — ${conflict.outputDir}`)}
        busy={runBusy}
        onCancel={queue.cancelOverwrite}
        onConfirm={queue.confirmOverwrite}
      />

      <ServerDirectoryPicker
        open={pickerTarget !== null}
        title="Choose a detector TIFF directory"
        initialPath={pickerInitialPath}
        onClose={() => setPickerTarget(null)}
        onSelect={(path) => {
          if (pickerTarget) detectorSets.setPath(pickerTarget.pairId, pickerTarget.role, path);
          setPickerTarget(null);
        }}
      />

      <ServerDirectoryPicker
        open={saveDirPickerOpen}
        title="Choose the alignment save directory"
        initialPath={effectiveSaveDir}
        onClose={() => setSaveDirPickerOpen(false)}
        onSelect={(path) => {
          setSaveDir(path);
          setSaveDirPickerOpen(false);
        }}
      />
    </Page>
  );
}
