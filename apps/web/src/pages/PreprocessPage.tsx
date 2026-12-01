import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import ServerDirectoryPicker from "../components/ServerDirectoryPicker";
import { clampInt } from "../lib/format";
import { isSafeSaveToName, pathBasename, quotedName, resolvedPath } from "../lib/paths";
import PreprocessCropWidget from "../components/PreprocessCropWidget";
import type { Bbox2d, CropBounds, U8GrayImage } from "../components/PreprocessCropWidget";
import RangeSlider from "../components/RangeSlider";
import { DETECTOR_LABELS, DetectorSetsInput, detectorSetTitle } from "../patterns/DatasetSelection";
import { OutputDirectory, OutputMap } from "../patterns/OutputSettings";
import { OverwriteDialog } from "../patterns/OverwriteDialog";
import { ValidationSummary } from "../patterns/ValidationSummary";
import { useQueuedSubmit, useSaveDirectory, useValidation } from "../patterns/workflowState";
import { Button } from "../ui/Button";
import { Checkbox, Field, NumberInput, SegmentedControl, TextInput } from "../ui/Controls";
import { Alert } from "../ui/Feedback";
import { ActionBar, Page, Panel } from "../ui/Layout";
import { Tooltip } from "../ui/Tooltip";
import { HttpError } from "../api/http";
import {
  cancelBboxAnalysis,
  fetchBboxAnalysisStatus,
  fetchPrimaryPreview,
  startBboxAnalysis,
  validateDatasets,
} from "../api/preprocess";
import type { BboxAnalysisStatusResponse, ValidateDatasetsResponse } from "../api/preprocess";
import { startRoiSaveJob } from "../api/jobs";
import type { RoiSaveConflict } from "../api/jobs";
import BboxAnalysisPanel from "./preprocess/BboxAnalysisPanel";
import type { BboxAnalysisState, DatasetUnit } from "./preprocess/types";
import { computeRangeBbox } from "./preprocess/utils";
import {
  bitDepthChoices,
  defaultOutputBits,
  maskCvalProblem,
  maskValue,
  needsWindow,
  parseMaskCval,
  prefilledMaskCval,
} from "./preprocess/dataTypes";
import type { OutputBits } from "./preprocess/dataTypes";
import { cx } from "../lib/cx";
import styles from "./preprocess/Preprocess.module.css";

/** Default quantiles of the intensity window (the server's defaults). */
const DEFAULT_LOWER_QUANTILE = "0.0001";
const DEFAULT_UPPER_QUANTILE = "0.9999";

const EMPTY_BBOX_ANALYSIS: BboxAnalysisState = {
  jobId: null,
  running: false,
  status: null,
  error: null,
};

type RoiSavePayload = Parameters<typeof startRoiSaveJob>[0];
type MetadataBboxChoice = "none" | "pending" | "accepted" | "declined";

function CommitNumberInput({
  value,
  min,
  max,
  ariaLabel,
  onCommit,
}: {
  value: number;
  min: number;
  max: number;
  ariaLabel: string;
  onCommit: (value: number) => void;
}) {
  const [draft, setDraft] = useState(String(value));
  const focusedRef = useRef(false);
  const cancellingRef = useRef(false);

  useEffect(() => {
    if (!focusedRef.current) setDraft(String(value));
  }, [value]);

  const commit = () => {
    focusedRef.current = false;
    if (cancellingRef.current) {
      cancellingRef.current = false;
      setDraft(String(value));
      return;
    }
    const trimmed = draft.trim();
    if (trimmed === "") {
      setDraft(String(value));
      return;
    }
    const parsed = Number(trimmed);
    if (Number.isFinite(parsed)) {
      onCommit(parsed);
      setDraft(String(clampInt(parsed, min, max)));
    } else {
      setDraft(String(value));
    }
  };

  return (
    <NumberInput
      inputMode="numeric"
      value={draft}
      min={min}
      max={max}
      step={1}
      aria-label={ariaLabel}
      onFocus={() => {
        focusedRef.current = true;
        cancellingRef.current = false;
      }}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") event.currentTarget.blur();
        if (event.key === "Escape") {
          cancellingRef.current = true;
          setDraft(String(value));
          event.currentTarget.blur();
        }
      }}
    />
  );
}

function BoundsRangeRow({
  axis,
  max,
  minRange,
  start,
  end,
  markers,
  onChange,
}: {
  axis: "X" | "Y" | "Z";
  max: number;
  minRange: number;
  start: number;
  end: number;
  markers?: number[];
  onChange: (next: { start: number; end: number }) => void;
}) {
  const displayStart = start + 1;
  const displayEnd = end;
  const explanation =
    axis === "Z"
      ? "Choose the first and last planes to include in the saved ROI."
      : `Choose the ${axis} limits of the saved ROI.`;

  return (
    <Tooltip content={explanation} block>
      <div className={styles.rangeRow}>
        <div className={styles.axis}>{axis}</div>
        <RangeSlider
          max={max}
          value={{ start, end }}
          minRange={minRange}
          markers={markers}
          ariaLabel={`${axis} bounds`}
          startAriaLabel={`${axis} minimum`}
          endAriaLabel={`${axis} maximum`}
          startAriaValueOffset={1}
          onChange={onChange}
        />
        <div className={styles.boundsInputs}>
          <CommitNumberInput
            value={displayStart}
            min={1}
            max={Math.max(1, end - minRange + 1)}
            ariaLabel={`${axis} minimum`}
            onCommit={(next) => onChange({ start: clampInt(next - 1, 0, end - minRange), end })}
          />
          <CommitNumberInput
            value={displayEnd}
            min={start + minRange}
            max={max}
            ariaLabel={`${axis} maximum`}
            onCommit={(next) => onChange({ start, end: clampInt(next, start + minRange, max) })}
          />
        </div>
      </div>
    </Tooltip>
  );
}

export default function PreprocessPage() {
  const [pickerOpenForId, setPickerOpenForId] = useState<string | null>(null);
  const [datasets, setDatasets] = useState<DatasetUnit[]>([
    { id: "primary", kind: "primary", path: null },
    { id: "secondary", kind: "secondary", path: null },
  ]);
  const [roundDownShapes, setRoundDownShapes] = useState(false);
  const previewAbortRef = useRef<AbortController | null>(null);
  const bboxGenerationRef = useRef(0);
  const bboxStartAbortRef = useRef<AbortController | null>(null);

  const [cropOpen, setCropOpen] = useState(false);
  const [maskCvalInput, setMaskCvalInput] = useState("0");
  const [noMask, setNoMask] = useState(false);
  const [bboxOutlinesVisible, setBboxOutlinesVisible] = useState(true);
  const [saveDirPickerOpen, setSaveDirPickerOpen] = useState(false);
  const [saveTargets, setSaveTargets] = useState<Record<string, string>>({});
  const [invertLut, setInvertLut] = useState(true);
  const [copyMetadataRisky, setCopyMetadataRisky] = useState(false);
  const [addPadding, setAddPadding] = useState(false);
  const [addedPaddingInput, setAddedPaddingInput] = useState("20");
  const [outputBits, setOutputBits] = useState<OutputBits>(8);
  const [lowerQuantileInput, setLowerQuantileInput] = useState(DEFAULT_LOWER_QUANTILE);
  const [upperQuantileInput, setUpperQuantileInput] = useState(DEFAULT_UPPER_QUANTILE);
  // Off by default: planes are saved at their own pixel size unless the user asks for a resize.
  const [interpolate, setInterpolate] = useState(false);
  const [interpolateXInput, setInterpolateXInput] = useState("2.0");
  const [interpolateYInput, setInterpolateYInput] = useState("2.0");
  const queue = useQueuedSubmit<RoiSavePayload, RoiSaveConflict>(startRoiSaveJob, () => "Save ROI job queued.");
  const saveRoiBusy = queue.busy;
  const saveRoiError = queue.error;
  const setSaveRoiError = queue.setError;
  const [crop, setCrop] = useState<CropBounds>({ x0: 0, x1: 0, y0: 0, y1: 0 });
  const [viewBounds, setViewBounds] = useState<CropBounds>({ x0: 0, x1: 0, y0: 0, y1: 0 });
  const [zCrop, setZCrop] = useState<{ z0: number; z1: number }>({ z0: 0, z1: 0 });
  const [previewZ, setPreviewZ] = useState(0);
  const [metadataBboxChoice, setMetadataBboxChoice] = useState<MetadataBboxChoice>("none");
  const [preview, setPreview] = useState<{
    loading: boolean;
    error: string | null;
    data: U8GrayImage | null;
  }>({ loading: false, error: null, data: null });
  const [bboxAnalysis, setBboxAnalysis] = useState<BboxAnalysisState>(EMPTY_BBOX_ANALYSIS);
  // Stopping an analysis that is no longer shown failed: the server may still be running it.
  const [bboxCancelError, setBboxCancelError] = useState<string | null>(null);

  const {
    validation,
    run: runValidationRequest,
    fail: failValidation,
    reset: resetValidation,
  } = useValidation<ValidateDatasetsResponse>();

  const validationPassed = Boolean(validation.data?.valid);
  // Validation requires one type across the folders.
  const inputDtype = validation.data?.datasets[0]?.dtype ?? null;
  const maskCval = parseMaskCval(maskCvalInput, noMask, inputDtype);
  const usesWindow = needsWindow(inputDtype, outputBits);
  // Outputs go next to the inputs unless a save directory is chosen for this validated set.
  const { saveDir: effectiveSaveDir, setSaveDir } = useSaveDirectory(
    validation.data,
    validation.data?.valid ? validation.data.datasets.map(resolvedPath) : null,
  );
  const primaryValidation = validation.data?.datasets?.[0] ?? null;
  const primaryShape2d = primaryValidation?.shape2d ?? null;
  const fullHeight = primaryShape2d?.[0] ?? null;
  const fullWidth = primaryShape2d?.[1] ?? null;
  const primaryPreviewDir = primaryValidation ? resolvedPath(primaryValidation) : null;
  const fullZ = validation.data?.xyzShapeExpected?.[2] ?? primaryValidation?.tifCount ?? null;
  const primaryCapabilities = primaryValidation?.preprocessCapabilities ?? null;
  const fibicsCapability = primaryCapabilities?.fibicsBbox ?? null;
  const reducedCapability = primaryCapabilities?.reducedPage ?? null;

  const bboxDerived = useMemo(() => {
    if (!fullZ) return null;
    if (bboxAnalysis.status?.status !== "completed" || !bboxAnalysis.status.runs) return null;

    const transitions: number[] = [];
    const transitionSeen = new Set<number>();
    for (const run of bboxAnalysis.status.runs) {
      const z0 = Math.floor(run.z0);
      if (z0 <= 0 || z0 >= fullZ) continue;
      if (transitionSeen.has(z0)) continue;
      transitionSeen.add(z0);
      transitions.push(z0);
    }
    transitions.sort((a, b) => a - b);

    const z = new Float64Array(fullZ);
    const xMin = new Float64Array(fullZ);
    const xMax = new Float64Array(fullZ);
    const yMin = new Float64Array(fullZ);
    const yMax = new Float64Array(fullZ);
    for (let i = 0; i < fullZ; i += 1) {
      z[i] = i;
      xMin[i] = Number.NaN;
      xMax[i] = Number.NaN;
      yMin[i] = Number.NaN;
      yMax[i] = Number.NaN;
    }

    const unique: Bbox2d[] = [];
    const seen = new Set<string>();

    let ux0: number | null = null;
    let uy0: number | null = null;
    let ux1: number | null = null;
    let uy1: number | null = null;

    let ix0: number | null = null;
    let iy0: number | null = null;
    let ix1: number | null = null;
    let iy1: number | null = null;

    for (const run of bboxAnalysis.status.runs) {
      const z0 = Math.max(0, Math.floor(run.z0));
      const z1 = Math.min(fullZ, Math.floor(run.z1));
      if (z1 <= z0) continue;

      if (run.kind === "empty" || run.x0 == null || run.y0 == null || run.x1 == null || run.y1 == null) {
        continue;
      }

      const bbox: Bbox2d = { x0: run.x0, y0: run.y0, x1: run.x1, y1: run.y1 };
      const key = `${bbox.x0},${bbox.y0},${bbox.x1},${bbox.y1}`;
      if (!seen.has(key)) {
        seen.add(key);
        unique.push(bbox);
      }

      if (ux0 == null) {
        ux0 = bbox.x0;
        uy0 = bbox.y0;
        ux1 = bbox.x1;
        uy1 = bbox.y1;
      } else {
        ux0 = Math.min(ux0, bbox.x0);
        uy0 = Math.min(uy0!, bbox.y0);
        ux1 = Math.max(ux1!, bbox.x1);
        uy1 = Math.max(uy1!, bbox.y1);
      }

      if (ix0 == null) {
        ix0 = bbox.x0;
        iy0 = bbox.y0;
        ix1 = bbox.x1;
        iy1 = bbox.y1;
      } else {
        ix0 = Math.max(ix0, bbox.x0);
        iy0 = Math.max(iy0!, bbox.y0);
        ix1 = Math.min(ix1!, bbox.x1);
        iy1 = Math.min(iy1!, bbox.y1);
      }

      for (let zi = z0; zi < z1; zi += 1) {
        xMin[zi] = bbox.x0;
        xMax[zi] = bbox.x1;
        yMin[zi] = bbox.y0;
        yMax[zi] = bbox.y1;
      }
    }

    const intersection =
      ix0 != null && iy0 != null && ix1 != null && iy1 != null && ix0 < ix1 && iy0 < iy1
        ? { x0: ix0, y0: iy0, x1: ix1, y1: iy1 }
        : null;

    const union =
      ux0 != null && uy0 != null && ux1 != null && uy1 != null && ux0 < ux1 && uy0 < uy1
        ? { x0: ux0, y0: uy0, x1: ux1, y1: uy1 }
        : null;

    return { z, xMin, xMax, yMin, yMax, unique, intersection, union, transitions };
  }, [bboxAnalysis.status, fullZ]);

  const rangeUnion = useMemo(() => {
    if (!bboxDerived) return null;
    return computeRangeBbox(
      zCrop.z0,
      zCrop.z1,
      bboxDerived.xMin,
      bboxDerived.xMax,
      bboxDerived.yMin,
      bboxDerived.yMax,
      "union",
    );
  }, [bboxDerived, zCrop.z0, zCrop.z1]);

  const rangeIntersection = useMemo(() => {
    if (!bboxDerived) return null;
    return computeRangeBbox(
      zCrop.z0,
      zCrop.z1,
      bboxDerived.xMin,
      bboxDerived.xMax,
      bboxDerived.yMin,
      bboxDerived.yMax,
      "intersection",
    );
  }, [bboxDerived, zCrop.z0, zCrop.z1]);

  const pickerDataset = useMemo(
    () => datasets.find((dataset) => dataset.id === pickerOpenForId) ?? null,
    [datasets, pickerOpenForId],
  );

  const pickerTitle =
    pickerDataset?.kind === "primary"
      ? "Choose the primary detector directory"
      : "Choose the secondary detector directory";

  const requestBboxCancel = useCallback((jobId: string | null) => {
    if (!jobId) return;
    setBboxCancelError(null);
    cancelBboxAnalysis(jobId).catch((error) => {
      setBboxCancelError(
        `Stopping the bounding box analysis failed: ${error instanceof Error ? error.message : "Unknown error"}`,
      );
    });
  }, []);

  const clearBboxAnalysis = useCallback(
    (cancelRunning: boolean) => {
      bboxGenerationRef.current += 1;
      bboxStartAbortRef.current?.abort();
      bboxStartAbortRef.current = null;
      if (cancelRunning && bboxAnalysis.running) {
        requestBboxCancel(bboxAnalysis.jobId);
      }
      setBboxAnalysis(EMPTY_BBOX_ANALYSIS);
    },
    [bboxAnalysis.jobId, bboxAnalysis.running, requestBboxCancel],
  );

  const handleCancelBboxAnalysis = useCallback(async () => {
    bboxGenerationRef.current += 1;
    bboxStartAbortRef.current?.abort();
    bboxStartAbortRef.current = null;
    const jobId = bboxAnalysis.jobId;
    if (!jobId) {
      setBboxAnalysis(EMPTY_BBOX_ANALYSIS);
      return;
    }
    try {
      await cancelBboxAnalysis(jobId);
      setBboxAnalysis(EMPTY_BBOX_ANALYSIS);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      setBboxAnalysis((prev) => ({ ...prev, error: message }));
    }
  }, [bboxAnalysis.jobId]);

  useEffect(() => {
    if (!validation.data?.valid) {
      setCropOpen(false);
      setPreview({ loading: false, error: null, data: null });
      previewAbortRef.current?.abort();
      previewAbortRef.current = null;
      clearBboxAnalysis(true);
      setMetadataBboxChoice("none");
      setBboxOutlinesVisible(true);
      setSaveDirPickerOpen(false);
    }
  }, [clearBboxAnalysis, validation.data?.valid]);

  useEffect(() => {
    if (!validation.data?.valid) return;
    const validated = validation.data.datasets;
    setSaveTargets((prev) => {
      const next = { ...prev };
      for (let idx = 0; idx < validated.length; idx += 1) {
        const key = datasets[idx]?.id ?? `dataset-${idx}`;
        if (next[key] != null) continue;
        const path = resolvedPath(validated[idx]);
        const base = path.length > 0 ? pathBasename(path) : "";
        next[key] = base.length > 0 ? `${base}_` : "";
      }
      return next;
    });
  }, [datasets, validation.data?.datasets, validation.data?.valid]);

  useEffect(() => {
    if (!cropOpen) return;
    if (!primaryPreviewDir) return;
    if (!fullWidth || !fullHeight || !fullZ) return;

    const cval = parseMaskCval(maskCvalInput, noMask, inputDtype);
    if (cval === undefined) {
      previewAbortRef.current?.abort();
      previewAbortRef.current = null;
      setPreview((previous) => (previous.loading ? { ...previous, loading: false } : previous));
      return;
    }

    previewAbortRef.current?.abort();
    const controller = new AbortController();
    previewAbortRef.current = controller;
    setPreview((previous) => ({ loading: true, error: null, data: previous.data }));

    const fitted =
      Math.abs(viewBounds.x0) < 0.5 &&
      Math.abs(viewBounds.y0) < 0.5 &&
      Math.abs(viewBounds.x1 - fullWidth) < 0.5 &&
      Math.abs(viewBounds.y1 - fullHeight) < 0.5;
    const region = fitted
      ? undefined
      : {
          x0: clampInt(Math.floor(viewBounds.x0), 0, fullWidth - 1),
          y0: clampInt(Math.floor(viewBounds.y0), 0, fullHeight - 1),
          x1: clampInt(Math.ceil(viewBounds.x1), 1, fullWidth),
          y1: clampInt(Math.ceil(viewBounds.y1), 1, fullHeight),
        };

    const timer = window.setTimeout(async () => {
      try {
        const data = await fetchPrimaryPreview(primaryPreviewDir, {
          cval,
          maxDim: 1024,
          z: clampInt(previewZ, 0, fullZ - 1),
          region,
          signal: controller.signal,
        });
        setPreview({ loading: false, error: null, data });
      } catch (error) {
        if (controller.signal.aborted) return;
        const message = error instanceof Error ? error.message : "Unknown error";
        setPreview((previous) => ({ loading: false, error: message, data: previous.data }));
      }
    }, 180);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [
    cropOpen,
    fullHeight,
    fullWidth,
    fullZ,
    inputDtype,
    maskCvalInput,
    noMask,
    previewZ,
    primaryPreviewDir,
    viewBounds,
  ]);

  useEffect(() => {
    if (!cropOpen) return;
    if (!bboxAnalysis.jobId) return;
    if (!bboxAnalysis.running) return;

    const controller = new AbortController();
    let timer: number | null = null;
    let gone = false;

    const poll = async () => {
      try {
        const status = await fetchBboxAnalysisStatus(bboxAnalysis.jobId as string, { signal: controller.signal });
        setBboxAnalysis((prev) => ({
          ...prev,
          status,
          running: status.status === "running",
          error: status.status === "failed" ? (status.error ?? "Bounding box analysis failed.") : null,
        }));
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof HttpError && error.status === 404) {
          // The server no longer has this analysis (it was restarted): asking again cannot bring it back.
          gone = true;
          setBboxAnalysis((prev) => ({
            ...prev,
            running: false,
            error: "The server no longer has this analysis (it may have been restarted). Run the analysis again.",
          }));
          return;
        }
        // Anything else (a network hiccup) is shown and asked again.
        const message = error instanceof Error ? error.message : "Unknown error";
        setBboxAnalysis((prev) => ({ ...prev, error: message }));
      } finally {
        if (!controller.signal.aborted && !gone) timer = window.setTimeout(poll, 1000);
      }
    };

    poll();
    return () => {
      controller.abort();
      if (timer) window.clearTimeout(timer);
    };
  }, [bboxAnalysis.jobId, bboxAnalysis.running, cropOpen]);

  const buildRoiSavePayload = (): RoiSavePayload | null => {
    if (!validation.data?.valid) return null;
    setSaveRoiError(null);

    const dir = effectiveSaveDir.trim();
    if (!dir) {
      setSaveRoiError("Choose a save directory before saving.");
      return null;
    }

    const plannedDatasets = validation.data.datasets.map((item, idx) => {
      const key = datasets[idx]?.id ?? `dataset-${idx}`;
      const sourceDir = resolvedPath(item);
      const saveTo = (saveTargets[key] ?? "").trim();
      return { sourceDir, saveTo };
    });

    const invalid = plannedDatasets.find((dataset) => !isSafeSaveToName(dataset.saveTo));
    if (invalid) {
      setSaveRoiError(`Invalid "Save to" name: ${quotedName(invalid.saveTo)}.`);
      return null;
    }

    const names = plannedDatasets.map((dataset) => dataset.saveTo);
    if (new Set(names).size !== names.length) {
      setSaveRoiError(`"Save to" names must be unique across datasets.`);
      return null;
    }

    const scaleXText = interpolateXInput.trim();
    const scaleYText = interpolateYInput.trim();
    const interpolateScaleX = interpolate ? (scaleXText === "" ? Number.NaN : Number(scaleXText)) : 1;
    const interpolateScaleY = interpolate ? (scaleYText === "" ? Number.NaN : Number(scaleYText)) : 1;
    if (
      !Number.isFinite(interpolateScaleX) ||
      !Number.isFinite(interpolateScaleY) ||
      interpolateScaleX <= 0 ||
      interpolateScaleY <= 0 ||
      interpolateScaleX > 10 ||
      interpolateScaleY > 10
    ) {
      setSaveRoiError("X and Y scale factors must be greater than 0 and at most 10.0.");
      return null;
    }

    if (maskCval === undefined) {
      setSaveRoiError(maskCvalProblem(maskCvalInput, noMask, inputDtype));
      return null;
    }
    const paddingText = addedPaddingInput.trim();
    if (addPadding && !/^\d+$/.test(paddingText)) {
      setSaveRoiError("Padding must be a whole number of voxels, 0 or more.");
      return null;
    }
    // The window quantiles are shown, and used, only when a window stretches the data.
    const lowerText = (usesWindow ? lowerQuantileInput : DEFAULT_LOWER_QUANTILE).trim();
    const upperText = (usesWindow ? upperQuantileInput : DEFAULT_UPPER_QUANTILE).trim();
    const lowerQuantile = lowerText === "" ? Number.NaN : Number(lowerText);
    const upperQuantile = upperText === "" ? Number.NaN : Number(upperText);
    if (!(
      Number.isFinite(lowerQuantile) &&
      Number.isFinite(upperQuantile) &&
      0 <= lowerQuantile &&
      lowerQuantile < upperQuantile &&
      upperQuantile <= 1
    )) {
      setSaveRoiError("Lower and upper quantile must satisfy 0 ≤ lower < upper ≤ 1.");
      return null;
    }

    return {
      saveDir: dir,
      datasets: plannedDatasets,
      roi: { x0: crop.x0, x1: crop.x1, y0: crop.y0, y1: crop.y1, z0: zCrop.z0, z1: zCrop.z1 },
      maskCval,
      addedPadding: addPadding ? Number.parseInt(paddingText, 10) : 0,
      outputBits,
      windowQuantiles: [lowerQuantile, upperQuantile],
      interpolateScaleX,
      interpolateScaleY,
      invertLut,
      copyMetadataRisky,
      overwrite: false,
      roundDownShapes,
    };
  };

  const handleRoiSave = () => {
    const payload = buildRoiSavePayload();
    if (payload) void queue.submit(payload);
  };

  const datasetPath = (kind: DatasetUnit["kind"]) => datasets.find((dataset) => dataset.kind === kind)?.path ?? null;

  const clearDatasets = () => {
    setDatasets((current) => current.map((item) => ({ ...item, path: null })));
    setPickerOpenForId(null);
    setSaveTargets({});
    resetValidation();
    setSaveRoiError(null);
  };

  const runValidation = async () => {
    const primaryPath = datasets.find((dataset) => dataset.kind === "primary")?.path?.trim();
    if (!primaryPath) {
      failValidation("Choose the primary detector directory before validating.");
      return;
    }

    setSaveTargets({});
    setSaveRoiError(null);
    const paths = datasets.flatMap((dataset) => {
      const path = dataset.path?.trim();
      return path ? [path] : [];
    });
    await runValidationRequest(
      (signal) => validateDatasets(paths, { roundDownShapes, signal }),
      (data) => {
        if (data.valid) {
          const dtype = data.datasets[0]?.dtype ?? null;
          // The first pixel suggests the cval when it is 0 or the type's maximum; it no longer sets Invert LUT.
          setMaskCvalInput(prefilledMaskCval(data.datasets[0]?.firstPixelValue, dtype));
          setNoMask(false);
          setOutputBits(defaultOutputBits(dtype));
        }
        setPickerOpenForId(null);
      },
    );
  };

  const returnToInputs = () => {
    previewAbortRef.current?.abort();
    previewAbortRef.current = null;
    clearBboxAnalysis(true);
    setCropOpen(false);
    setPreview({ loading: false, error: null, data: null });
    setSaveTargets({});
    resetValidation();
    setSaveRoiError(null);
  };

  return (
    <Page
      title="Preprocess"
      wide={cropOpen}
      actions={
        validationPassed ? (
          <Button variant="secondary" disabled={validation.loading || saveRoiBusy} onClick={returnToInputs}>
            Return
          </Button>
        ) : undefined
      }
    >
      {!validationPassed ? (
        <DetectorSetsInput
          sets={[{ id: "set-1", primaryPath: datasetPath("primary"), secondaryPath: datasetPath("secondary") }]}
          explanations={{
            primary: "Choose the SE or InLens TIFF stack used for previews and ROI selection.",
            secondary: "Optionally choose the matching BSE or ESB TIFF stack. It will use the same ROI.",
          }}
          onChoose={(_setId, role) => setPickerOpenForId(role)}
          onClear={clearDatasets}
          options={
            <Checkbox
              label="Round down shapes"
              explanation="Trim detector stacks to their shared dimensions when their shapes differ slightly."
              checked={roundDownShapes}
              disabled={validation.loading}
              onChange={(event) => {
                setRoundDownShapes(event.target.checked);
                resetValidation();
              }}
            />
          }
          validating={validation.loading}
          onValidate={() => void runValidation()}
        />
      ) : null}

      {validation.error ? (
        <Alert tone="danger" role="alert">
          {validation.error}
        </Alert>
      ) : null}
      {bboxCancelError ? (
        <Alert tone="danger" role="alert">
          {bboxCancelError}
        </Alert>
      ) : null}

      {validation.data ? (
        <>
          <ValidationSummary
            valid={validation.data.valid}
            title="Sets of paired detectors"
            reasons={validation.data.reasons}
            items={[
              {
                key: "set-1",
                title: detectorSetTitle(0, 1),
                valid: validation.data.datasets.every((item) => item.valid),
                paths: validation.data.datasets.map(
                  (item, idx) => `${DETECTOR_LABELS[datasets[idx]?.kind ?? "primary"]}: ${resolvedPath(item)}`,
                ),
                meta: (
                  <span>
                    XYZ [{validation.data.datasets[0]?.shape2d?.[1] ?? "?"},{" "}
                    {validation.data.datasets[0]?.shape2d?.[0] ?? "?"}, {validation.data.datasets[0]?.tifCount ?? "?"}]
                  </span>
                ),
                reasons: validation.data.datasets.flatMap((item) => item.reasons),
              },
            ]}
          />

          {cropOpen && validation.data.valid && fullWidth && fullHeight ? (
            <Panel className={styles.cropCard} aria-label="Crop selection">
              <h3 className={styles.stepHeading}>1) Visualize the planes</h3>
              <div className={styles.cropControls}>
                <div className={styles.cropControlsLeft}>
                  <Field
                    label={metadataBboxChoice === "accepted" ? "Mask cval (Fibics metadata)" : "Mask cval"}
                    explanation={
                      inputDtype === "float32"
                        ? "Pixel value of the empty masked area around the specimen, or NaN. Non-finite pixels are always masked."
                        : "Pixel value of the empty masked area around the specimen."
                    }
                    error={noMask ? undefined : (maskCvalProblem(maskCvalInput, noMask, inputDtype) ?? undefined)}
                  >
                    <TextInput
                      inputMode={inputDtype === "float32" ? "text" : "numeric"}
                      className={styles.maskCvalInput}
                      value={maskCvalInput}
                      disabled={metadataBboxChoice === "accepted" || noMask}
                      onChange={(event) => {
                        setMaskCvalInput(event.target.value);
                        setSaveRoiError(null);
                        if (
                          bboxAnalysis.status?.source !== "metadata" &&
                          (bboxAnalysis.running || bboxAnalysis.jobId || bboxAnalysis.status)
                        ) {
                          clearBboxAnalysis(true);
                        }
                      }}
                    />
                  </Field>
                  {metadataBboxChoice === "accepted" ? null : (
                    <Checkbox
                      className={styles.noMaskCheck}
                      label="No mask"
                      explanation={
                        inputDtype === "float32"
                          ? "Nothing is masked by value; non-finite pixels (NaN, ±Inf) are still masked, and so is the added padding."
                          : "Nothing is masked by value, only the added padding."
                      }
                      checked={noMask}
                      onChange={(event) => {
                        setNoMask(event.target.checked);
                        setSaveRoiError(null);
                        if (
                          bboxAnalysis.status?.source !== "metadata" &&
                          (bboxAnalysis.running || bboxAnalysis.jobId || bboxAnalysis.status)
                        ) {
                          clearBboxAnalysis(true);
                        }
                      }}
                    />
                  )}
                  {metadataBboxChoice === "none" || metadataBboxChoice === "declined" ? (
                    <Tooltip content="Detect the specimen bounds on each plane so the ROI can match them automatically.">
                      <Button
                        variant="secondary"
                        disabled={
                          !primaryPreviewDir ||
                          bboxAnalysis.running ||
                          reducedCapability?.status === "inconsistent" ||
                          maskCval === undefined
                        }
                        onClick={async () => {
                          if (!primaryPreviewDir) return;
                          const cval = maskCval;
                          if (cval === undefined) return;

                          bboxGenerationRef.current += 1;
                          const generation = bboxGenerationRef.current;
                          bboxStartAbortRef.current?.abort();
                          const controller = new AbortController();
                          bboxStartAbortRef.current = controller;

                          setBboxAnalysis({ ...EMPTY_BBOX_ANALYSIS, running: true });
                          try {
                            const { jobId } = await startBboxAnalysis(primaryPreviewDir, {
                              cval,
                              roundDownShapes,
                              signal: controller.signal,
                            });
                            if (controller.signal.aborted || generation !== bboxGenerationRef.current) {
                              void cancelBboxAnalysis(jobId).catch(() => undefined);
                              return;
                            }
                            setBboxAnalysis({ ...EMPTY_BBOX_ANALYSIS, jobId, running: true });
                          } catch (error) {
                            if (controller.signal.aborted || generation !== bboxGenerationRef.current) return;
                            const message = error instanceof Error ? error.message : "Unknown error";
                            setBboxAnalysis({ ...EMPTY_BBOX_ANALYSIS, error: message });
                          } finally {
                            if (bboxStartAbortRef.current === controller) {
                              bboxStartAbortRef.current = null;
                            }
                          }
                        }}
                      >
                        Run bounding box analysis
                      </Button>
                    </Tooltip>
                  ) : null}
                  {metadataBboxChoice === "declined" && fibicsCapability?.available ? (
                    <Button
                      variant="secondary"
                      disabled={bboxAnalysis.running}
                      title="Use specimen bounds stored in Fibics metadata instead of detecting them from pixels."
                      onClick={() => {
                        clearBboxAnalysis(true);
                        setMetadataBboxChoice("pending");
                      }}
                    >
                      Use Fibics metadata instead
                    </Button>
                  ) : null}
                  {metadataBboxChoice === "accepted" ? (
                    <Button
                      variant="secondary"
                      title="Detect specimen bounds from the TIFF pixel values instead of using metadata."
                      onClick={() => {
                        setMetadataBboxChoice("declined");
                        clearBboxAnalysis(false);
                      }}
                    >
                      Use pixel analysis instead
                    </Button>
                  ) : null}
                </div>
              </div>

              {metadataBboxChoice === "pending" &&
              fibicsCapability?.available &&
              fibicsCapability.runs &&
              fibicsCapability.cval != null &&
              fullZ &&
              primaryPreviewDir ? (
                <div className={styles.metadataPrompt}>
                  <Alert tone="accent">Use detected Fibics bounding boxes with cval={fibicsCapability.cval}?</Alert>
                  <div className={styles.metadataActions}>
                    <Button
                      variant="primary"
                      title="Use the specimen bounds and mask value stored in Fibics metadata."
                      onClick={() => {
                        const now = Date.now();
                        const status: BboxAnalysisStatusResponse = {
                          jobId: "metadata",
                          dir: primaryPreviewDir,
                          cval: String(fibicsCapability.cval),
                          roundDownShapes: false,
                          canonicalShape2d: null,
                          source: "metadata",
                          approximate: false,
                          reducedShape2d: null,
                          safetyMarginReducedPx: null,
                          workersUsed: null,
                          status: "completed",
                          processed: fullZ,
                          total: fullZ,
                          createdAtMs: now,
                          finishedAtMs: now,
                          nowMs: now,
                          error: null,
                          runs: fibicsCapability.runs,
                        };
                        setMaskCvalInput(String(fibicsCapability.cval));
                        setNoMask(false);
                        setSaveRoiError(null);
                        setMetadataBboxChoice("accepted");
                        setBboxAnalysis({ jobId: "metadata", running: false, status, error: null });
                      }}
                    >
                      Use metadata
                    </Button>
                    <Button
                      variant="secondary"
                      title="Ignore the stored bounds and detect them from TIFF pixel values."
                      onClick={() => setMetadataBboxChoice("declined")}
                    >
                      Use pixel analysis
                    </Button>
                  </div>
                </div>
              ) : null}

              {metadataBboxChoice !== "accepted" && reducedCapability?.status === "inconsistent" ? (
                <Alert tone="danger" role="alert">
                  Reduced TIFF pages are inconsistent across this stack. Pixel analysis is disabled so it cannot
                  silently fall back to the very large full-resolution planes.
                </Alert>
              ) : null}

              <BboxAnalysisPanel analysis={bboxAnalysis} derived={bboxDerived} onCancel={handleCancelBboxAnalysis} />

              {preview.error ? (
                <Alert tone="danger" role="alert">
                  {preview.error}
                </Alert>
              ) : null}
              {fullZ ? (
                <Tooltip content="Choose which Z plane to display in the ROI preview." block>
                  <div className={styles.previewRow}>
                    <label htmlFor="preprocess-preview-z">Preview plane Z</label>
                    <input
                      id="preprocess-preview-z"
                      type="range"
                      min={1}
                      max={fullZ}
                      step={1}
                      value={previewZ + 1}
                      onChange={(event) => setPreviewZ(clampInt(event.target.valueAsNumber - 1, 0, fullZ - 1))}
                    />
                    <CommitNumberInput
                      value={previewZ + 1}
                      min={1}
                      max={fullZ}
                      ariaLabel="Preview plane Z"
                      onCommit={(value) => setPreviewZ(clampInt(value - 1, 0, fullZ - 1))}
                    />
                    <span>of {fullZ}</span>
                  </div>
                </Tooltip>
              ) : null}

              <div className={styles.cropWidgetWrap} aria-busy={preview.loading}>
                <PreprocessCropWidget
                  fullWidth={fullWidth}
                  fullHeight={fullHeight}
                  crop={crop}
                  view={viewBounds}
                  preview={preview.data}
                  bboxOverlays={bboxDerived?.unique ?? null}
                  bboxIntersection={rangeIntersection}
                  bboxUnion={rangeUnion}
                  bboxOutlinesVisible={bboxOutlinesVisible}
                  onToggleBboxOutlines={() => setBboxOutlinesVisible((previous) => !previous)}
                  onCropChange={(next) => {
                    setCrop(next);
                    setSaveRoiError(null);
                  }}
                  onViewChange={setViewBounds}
                />
                {preview.loading ? <div className={styles.loadingOverlay}>Loading preview…</div> : null}
              </div>

              {fullWidth && fullHeight && fullZ ? (
                <>
                  <h3 className={styles.stepHeading}>2) Select the XYZ ROI bounds</h3>
                  <section className={styles.boundsCard} aria-label="Selected crop bounds">
                    <BoundsRangeRow
                      axis="Z"
                      max={fullZ}
                      minRange={1}
                      start={zCrop.z0}
                      end={zCrop.z1}
                      markers={bboxDerived?.transitions}
                      onChange={(next) => {
                        setZCrop({ z0: next.start, z1: next.end });
                        setSaveRoiError(null);
                      }}
                    />

                    <div className={styles.separator} aria-hidden="true" />

                    {bboxDerived ? (
                      <>
                        <div className={styles.matchRow}>
                          <span className={styles.matchLabel}>Match X and Y to:</span>
                          <div className={styles.matchButtons}>
                            <Tooltip content="Use the smallest rectangle that contains the specimen on every selected Z plane.">
                              <Button
                                variant="secondary"
                                className={cx(styles.matchButton, styles.union)}
                                disabled={!rangeUnion}
                                onClick={() => {
                                  if (!rangeUnion) return;
                                  const x0 = clampInt(rangeUnion.x0, 0, fullWidth - 16);
                                  const x1 = clampInt(rangeUnion.x1, x0 + 16, fullWidth);
                                  const y0 = clampInt(rangeUnion.y0, 0, fullHeight - 16);
                                  const y1 = clampInt(rangeUnion.y1, y0 + 16, fullHeight);
                                  if (x0 < x1 && y0 < y1) {
                                    setCrop({ x0, x1, y0, y1 });
                                    setSaveRoiError(null);
                                  }
                                }}
                              >
                                <span className={styles.swatch} aria-hidden="true" />
                                Union bbox
                              </Button>
                            </Tooltip>
                            <Tooltip content="Use only the area occupied by the specimen on every selected Z plane.">
                              <Button
                                variant="secondary"
                                className={cx(styles.matchButton, styles.intersection)}
                                disabled={!rangeIntersection}
                                onClick={() => {
                                  if (!rangeIntersection) return;
                                  const x0 = clampInt(rangeIntersection.x0, 0, fullWidth - 16);
                                  const x1 = clampInt(rangeIntersection.x1, x0 + 16, fullWidth);
                                  const y0 = clampInt(rangeIntersection.y0, 0, fullHeight - 16);
                                  const y1 = clampInt(rangeIntersection.y1, y0 + 16, fullHeight);
                                  if (x0 < x1 && y0 < y1) {
                                    setCrop({ x0, x1, y0, y1 });
                                    setSaveRoiError(null);
                                  }
                                }}
                              >
                                <span className={styles.swatch} aria-hidden="true" />
                                Intersection bbox
                              </Button>
                            </Tooltip>
                          </div>
                        </div>
                        <div className={styles.manualChoice}>or choose X and Y manually:</div>
                      </>
                    ) : null}

                    <div className={styles.xyGrid}>
                      <BoundsRangeRow
                        axis="X"
                        max={fullWidth}
                        minRange={16}
                        start={crop.x0}
                        end={crop.x1}
                        onChange={(next) => {
                          setCrop((previous) => ({ ...previous, x0: next.start, x1: next.end }));
                          setSaveRoiError(null);
                        }}
                      />
                      <BoundsRangeRow
                        axis="Y"
                        max={fullHeight}
                        minRange={16}
                        start={crop.y0}
                        end={crop.y1}
                        onChange={(next) => {
                          setCrop((previous) => ({ ...previous, y0: next.start, y1: next.end }));
                          setSaveRoiError(null);
                        }}
                      />
                    </div>
                    <div className={styles.roiShape}>
                      XYZ shape:{" "}
                      <span className={styles.roiShapeValue}>
                        {crop.x1 - crop.x0} x {crop.y1 - crop.y0} x {zCrop.z1 - zCrop.z0}
                      </span>
                    </div>
                  </section>
                </>
              ) : null}

              {validation.data?.valid ? (
                <>
                  <h3 className={styles.stepHeading}>3) Make changes to the data</h3>
                  <Panel aria-label="Changes to the data">
                    <div className={styles.saveOptions} aria-label="Save output options">
                      <Checkbox
                        label="Invert LUT"
                        explanation="Invert pixel brightness in the saved TIFFs."
                        checked={invertLut}
                        disabled={saveRoiBusy}
                        onChange={(event) => {
                          setInvertLut(event.target.checked);
                          setSaveRoiError(null);
                        }}
                      />
                      <Checkbox
                        label="Copy metadata (risky)"
                        explanation="Copy source TIFF metadata even though some fields may no longer match the cropped output."
                        checked={copyMetadataRisky}
                        disabled={saveRoiBusy}
                        onChange={(event) => {
                          setCopyMetadataRisky(event.target.checked);
                          setSaveRoiError(null);
                        }}
                      />
                      <div className={styles.paddingOption}>
                        <Checkbox
                          label="Add padding"
                          explanation="Add this many voxels around each side of the selected X/Y ROI."
                          checked={addPadding}
                          disabled={saveRoiBusy}
                          onChange={(event) => {
                            setAddPadding(event.target.checked);
                            setSaveRoiError(null);
                          }}
                        />
                        <NumberInput
                          aria-label="Padding"
                          className={styles.paddingInput}
                          inputMode="numeric"
                          min={0}
                          value={addedPaddingInput}
                          disabled={saveRoiBusy || !addPadding}
                          onChange={(event) => {
                            const next = event.target.value;
                            if (next.trim() === "") {
                              setAddedPaddingInput("0");
                              setSaveRoiError(null);
                              return;
                            }
                            const asInt = Number.parseInt(next, 10);
                            if (!Number.isFinite(asInt) || asInt < 0) return;
                            setAddedPaddingInput(String(asInt));
                            setSaveRoiError(null);
                          }}
                        />
                        <span className={styles.paddingUnit}>voxels</span>
                      </div>
                    </div>
                    <div className={styles.bitDepthRow} aria-label="Bit depth of the saved data">
                      <span>{bitDepthChoices(inputDtype).intro}</span>
                      <SegmentedControl
                        value={String(outputBits) as "8" | "16"}
                        label="Bit depth of the saved data"
                        onChange={(value) => {
                          setOutputBits(Number(value) as OutputBits);
                          setSaveRoiError(null);
                        }}
                        options={bitDepthChoices(inputDtype).options.map((option) => ({
                          ...option,
                          disabled: saveRoiBusy,
                        }))}
                      />
                      {usesWindow ? (
                        <>
                          <Field
                            inline
                            label="Lower quantile"
                            explanation="Values below this quantile of the stack's valid pixels become black (0)."
                            className={styles.quantileField}
                          >
                            <NumberInput
                              inputMode="decimal"
                              min={0}
                              max={1}
                              step="any"
                              value={lowerQuantileInput}
                              disabled={saveRoiBusy}
                              onChange={(event) => {
                                setLowerQuantileInput(event.target.value);
                                setSaveRoiError(null);
                              }}
                            />
                          </Field>
                          <Field
                            inline
                            label="Upper quantile"
                            explanation="Values above this quantile of the stack's valid pixels become the brightest valid value."
                            className={styles.quantileField}
                          >
                            <NumberInput
                              inputMode="decimal"
                              min={0}
                              max={1}
                              step="any"
                              value={upperQuantileInput}
                              disabled={saveRoiBusy}
                              onChange={(event) => {
                                setUpperQuantileInput(event.target.value);
                                setSaveRoiError(null);
                              }}
                            />
                          </Field>
                        </>
                      ) : null}
                    </div>
                    <p className={styles.maskNote}>
                      Note: masked pixels will have value {maskValue(outputBits)}.
                      {outputBits === 16 ? " Denoise accepts 8-bit data only." : null}
                    </p>
                    <div className={styles.resizeRow} aria-label="Resize settings for saved planes">
                      <Checkbox
                        label="Resize the XY planes"
                        explanation="Off: save planes at their cropped size, ignoring the X and Y scale factors."
                        checked={interpolate}
                        disabled={saveRoiBusy}
                        onChange={(event) => {
                          setInterpolate(event.target.checked);
                          setSaveRoiError(null);
                        }}
                      />
                      <Field
                        inline
                        label="X scale factor"
                        explanation="Scale the saved width. Use 1.0 to preserve it or 2.0 to double it."
                        className={styles.scaleField}
                      >
                        <NumberInput
                          inputMode="decimal"
                          min={0}
                          max={10}
                          step={1}
                          value={interpolateXInput}
                          disabled={saveRoiBusy || !interpolate}
                          onChange={(event) => {
                            setInterpolateXInput(event.target.value);
                            setSaveRoiError(null);
                          }}
                        />
                      </Field>
                      <Field
                        inline
                        label="Y scale factor"
                        explanation="Scale the saved height. Use 1.0 to preserve it or 2.0 to double it."
                        className={styles.scaleField}
                      >
                        <NumberInput
                          inputMode="decimal"
                          min={0}
                          max={10}
                          step={1}
                          value={interpolateYInput}
                          disabled={saveRoiBusy || !interpolate}
                          onChange={(event) => {
                            setInterpolateYInput(event.target.value);
                            setSaveRoiError(null);
                          }}
                        />
                      </Field>
                    </div>
                  </Panel>

                  <h3 className={styles.stepHeading}>4) Choose where to save</h3>
                  <Panel aria-label="Save options">
                    <OutputDirectory
                      value={effectiveSaveDir}
                      disabled={saveRoiBusy}
                      onChoose={() => setSaveDirPickerOpen(true)}
                    />

                    <OutputMap
                      rows={validation.data.datasets.map((item, idx) => {
                        const key = datasets[idx]?.id ?? `dataset-${idx}`;
                        const sourcePath = resolvedPath(item);
                        return {
                          key: `${key}-${idx}`,
                          source: sourcePath,
                          value: saveTargets[key] ?? "",
                          label: `${sourcePath} output folder`,
                          disabled: saveRoiBusy,
                          onChange: (value: string) => {
                            setSaveTargets((prev) => ({ ...prev, [key]: value }));
                            setSaveRoiError(null);
                          },
                        };
                      })}
                    />
                  </Panel>
                </>
              ) : null}
            </Panel>
          ) : null}

          {validation.data.valid ? (
            <ActionBar align="center">
              {cropOpen ? (
                <Button
                  variant="primary"
                  busy={saveRoiBusy}
                  disabled={!effectiveSaveDir || !validation.data?.valid}
                  onClick={handleRoiSave}
                >
                  Save ROI
                </Button>
              ) : null}
              {!cropOpen ? (
                <Button
                  variant="primary"
                  disabled={validation.loading || !fullWidth || !fullHeight || !fullZ}
                  onClick={() => {
                    if (!fullWidth || !fullHeight || !fullZ) return;
                    const nextZ = fullZ ?? 0;
                    setCrop({ x0: 0, y0: 0, x1: fullWidth, y1: fullHeight });
                    setViewBounds({ x0: 0, y0: 0, x1: fullWidth, y1: fullHeight });
                    setZCrop({ z0: 0, z1: nextZ });
                    setPreviewZ(0);
                    setMetadataBboxChoice(
                      fibicsCapability?.available && fibicsCapability.runs && fibicsCapability.cval != null
                        ? "pending"
                        : "none",
                    );
                    setCropOpen(true);
                  }}
                >
                  Start preprocessing
                </Button>
              ) : null}
            </ActionBar>
          ) : null}
          {saveRoiError ? (
            <Alert tone="danger" role="alert">
              {saveRoiError}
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
        paths={(queue.conflicts ?? []).map((conflict) => `${conflict.saveTo} → ${conflict.outputDir}`)}
        busy={saveRoiBusy}
        onCancel={queue.cancelOverwrite}
        onConfirm={queue.confirmOverwrite}
      />

      <ServerDirectoryPicker
        open={!validationPassed && pickerOpenForId !== null}
        title={pickerTitle}
        initialPath={pickerDataset?.path ?? null}
        onClose={() => setPickerOpenForId(null)}
        onSelect={(path) => {
          if (!pickerDataset) return;
          setDatasets((current) =>
            current.map((dataset) => (dataset.id === pickerDataset.id ? { ...dataset, path } : dataset)),
          );
          resetValidation();
          setPickerOpenForId(null);
        }}
      />

      <ServerDirectoryPicker
        open={saveDirPickerOpen}
        title="Choose the save directory"
        initialPath={effectiveSaveDir}
        onClose={() => setSaveDirPickerOpen(false)}
        onSelect={(path) => {
          setSaveDir(path);
          setSaveRoiError(null);
          setSaveDirPickerOpen(false);
        }}
      />
    </Page>
  );
}
