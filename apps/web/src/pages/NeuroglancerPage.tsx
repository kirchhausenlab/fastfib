import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLocation } from "react-router";

import {
  fetchNeuroglancerConfig,
  fetchNeuroglancerDatasets,
  neuroglancerDataUrl,
  openNeuroglancerDataset,
  startNeuroglancerConversion,
  updateNeuroglancerDatasetDescription,
  updateNeuroglancerDatasetHashtags,
  validateNeuroglancerConversion,
} from "../api/neuroglancer";
import type {
  NeuroglancerConfig,
  NeuroglancerUnreadableDataset,
  NeuroglancerConflict,
  NeuroglancerConversionPayload,
  NeuroglancerLayerInput,
  NeuroglancerLayerKind,
  NeuroglancerLibraryHashtag,
  NeuroglancerManifest,
  NeuroglancerValidationResponse,
  VoxelOffset,
  VoxelSizeNm,
} from "../api/neuroglancer";
import ServerDirectoryPicker from "../components/ServerDirectoryPicker";
import { AdvancedOptions } from "../patterns/AdvancedOptions";
import { OverwriteDialog } from "../patterns/OverwriteDialog";
import { ValidationSummary } from "../patterns/ValidationSummary";
import { useQueuedSubmit, useValidation } from "../patterns/workflowState";
import workflowStyles from "../patterns/Workflow.module.css";
import { Button, IconButton } from "../ui/Button";
import { Checkbox, Field, NumberInput, SegmentedControl, Select, TextArea, TextInput } from "../ui/Controls";
import { Dialog } from "../ui/Dialog";
import { Alert, Badge, EmptyState } from "../ui/Feedback";
import { ActionBar, Page, Panel, PathDisplay } from "../ui/Layout";
import { Tooltip } from "../ui/Tooltip";
import { cx } from "../lib/cx";
import styles from "./NeuroglancerPage.module.css";

// The Markdown renderer is needed only for dataset descriptions: load it with the first one shown.
const ReactMarkdown = lazy(() => import("react-markdown"));
import { normalizePathname } from "../lib/paths";

type XyzDraft = { x: string; y: string; z: string };
type LayerRow = Omit<NeuroglancerLayerInput, "offsetXyz"> & { id: string; offsetXyz: XyzDraft };
type BoxRow = { id: string; name: string; offsetXyz: XyzDraft; sizeXyz: XyzDraft };
type InspectedLayer = NeuroglancerValidationResponse["layers"][number];
type TabKey = "convert" | "library";
type LibrarySortKey = "name" | "updated";
/** "fit" fills the preview frame (cropping the image); "full" shows the whole image. */
type CoverMode = "fit" | "full";
type SortOrder = "asc" | "desc";
/** The description and hashtags of a dataset, edited together. */
type MetadataEditorState = {
  dataset: NeuroglancerManifest;
  description: string;
  hashtags: string;
  saving: boolean;
  error: string | null;
};

const DEFAULT_VOXEL_DRAFT: XyzDraft = { x: "1", y: "1", z: "1" };
const NO_OFFSET_DRAFT: XyzDraft = { x: "0", y: "0", z: "0" };
const DEFAULT_BOX_SIZE_DRAFT: XyzDraft = { x: "1", y: "1", z: "1" };
const AXES = ["x", "y", "z"] as const;
const SAFE_NAME = /^[A-Za-z0-9._-]+$/;
const COLOR = /^#[0-9A-Fa-f]{6}$/;
const DESCRIPTION_MAX_LENGTH = 10_000;
// Wait for typing to pause before asking the server for the filtered library.
const LIBRARY_FILTER_DELAY_MS = 250;

function parseStrictNumber(raw: string): number {
  const trimmed = raw.trim();
  if (trimmed === "") return Number.NaN;
  return Number(trimmed);
}

function parseXyz(draft: XyzDraft): VoxelOffset {
  return {
    x: parseStrictNumber(draft.x),
    y: parseStrictNumber(draft.y),
    z: parseStrictNumber(draft.z),
  };
}

function findInspectedLayer(
  layer: LayerRow,
  index: number,
  layerCount: number,
  validation: NeuroglancerValidationResponse | null,
  validatedById: Record<string, InspectedLayer>,
): InspectedLayer | undefined {
  if (!validation) return undefined;
  return (
    validatedById[layer.id] ??
    validation.layers.find((item) => item.sourceDir === layer.sourceDir) ??
    (validation.layers.length === layerCount ? validation.layers[index] : undefined)
  );
}

function boxProblem(
  box: BoxRow,
  index: number,
  existingNames: Set<string>,
  extent: [number, number, number] | null | undefined,
): string | null {
  const boxName = box.name.trim();
  if (!isSafeName(boxName)) return `Box #${index + 1} has an unsafe name.`;
  if (existingNames.has(boxName)) return `Box ${boxName}: the name is already used by a layer or another box.`;
  const parsedOffset = parseXyz(box.offsetXyz);
  const parsedSize = parseXyz(box.sizeXyz);
  const offset = AXES.map((axis) => parsedOffset[axis]);
  const size = AXES.map((axis) => parsedSize[axis]);
  if (!offset.every((value) => Number.isInteger(value) && value >= 0)) {
    return `Box ${boxName}: the offset must be whole numbers of voxels, 0 or more.`;
  }
  if (!size.every((value) => Number.isInteger(value) && value >= 1)) {
    return `Box ${boxName}: the size must be whole numbers of voxels, 1 or more.`;
  }
  if (extent && size.some((value, axis) => offset[axis] + value > extent[axis])) {
    return `Box ${boxName}: at ${formatOffset(parsedOffset)} it does not fit inside the first layer (XYZ ${formatShape(extent)}).`;
  }
  return null;
}

type AdvancedSettings = { chunk: string; shard: string; compressor: string; level: string; verify: string };

/** The server's conversion defaults, as typed in the form. */
function advancedDefaults(config: NeuroglancerConfig): AdvancedSettings {
  const { defaults } = config;
  return {
    chunk: defaults.chunk_shape_zyx.join(", "),
    shard: defaults.shard_shape_zyx.join(", "),
    compressor: defaults.compressor,
    level: String(defaults.compressor_level),
    verify: String(defaults.verify_samples),
  };
}

function createId(prefix: string) {
  const randomId = globalThis.crypto?.randomUUID?.();
  if (randomId) return `${prefix}_${randomId}`;
  return `${prefix}_${Date.now()}_${Math.random().toString(16).slice(2)}`;
}

function slugifyLocal(value: string): string {
  const text = value
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "_")
    .replace(/_+/g, "_")
    .replace(/^[._-]+|[._-]+$/g, "");
  return text || "dataset";
}

function parseShapeInput(value: string): [number, number, number] | null {
  const parts = value
    .trim()
    .split(/[,\s]+/)
    .filter(Boolean);
  if (parts.length !== 3) return null;
  const parsed = parts.map((part) => Number(part));
  if (!parsed.every((part) => Number.isInteger(part) && part > 0)) return null;
  return [parsed[0], parsed[1], parsed[2]];
}

function parseIntegerInput(value: string, min: number, max: number): number | null {
  const parsed = Number(value.trim());
  if (!Number.isInteger(parsed) || parsed < min || parsed > max) return null;
  return parsed;
}

function parseHashtagInput(value: string): string[] {
  const parts = value
    .split(/[,\s]+/)
    .map((part) => part.trim())
    .filter(Boolean);
  const seen = new Set<string>();
  const tags: string[] = [];
  for (const part of parts) {
    const body = part.replace(/^#+/, "").trim();
    if (!body) continue;
    const tag = `#${body}`;
    const key = tag.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    tags.push(tag);
  }
  return tags;
}

function advancedSettingsError(
  chunk: [number, number, number] | null,
  shard: [number, number, number] | null,
  compressed: boolean,
  level: number | null,
  samples: number | null,
): string | null {
  if (!chunk) return "Chunk ZYX must be three positive integers.";
  if (!shard) return "Shard ZYX must be three positive integers.";
  if (compressed && level === null) return "Compression level must be an integer from 0 to 9.";
  if (samples === null) return "Verify samples must be an integer from 0 to 1000.";
  return null;
}

function isSafeName(name: string): boolean {
  return SAFE_NAME.test(name) && !name.startsWith(".");
}

function cheapConversionError(
  datasetName: string,
  outputSlug: string,
  voxel: VoxelSizeNm,
  layers: LayerRow[],
  boxes: BoxRow[],
  advancedError: string | null,
  validation: NeuroglancerValidationResponse | null,
  validatedById: Record<string, InspectedLayer>,
): string | null {
  if (!datasetName.trim()) return "Dataset name is required.";
  const outputName = outputSlug.trim();
  if (!isSafeName(outputName)) {
    return "Save name must use only letters, numbers, '.', '_', or '-' and must not start with '.'.";
  }
  if (![voxel.x, voxel.y, voxel.z].every((value) => Number.isFinite(value) && value > 0)) {
    return "Voxel size values must all be finite and greater than zero.";
  }
  const extent =
    (layers[0] ? findInspectedLayer(layers[0], 0, layers.length, validation, validatedById)?.xyzShape : undefined) ??
    validation?.xyzShape ??
    undefined;
  const names = new Set<string>();
  for (const [index, layer] of layers.entries()) {
    const layerName = layer.name.trim();
    if (!isSafeName(layerName)) {
      return `Layer #${index + 1} has an unsafe name.`;
    }
    if (names.has(layerName)) return `Duplicate layer name: ${layerName}.`;
    names.add(layerName);
    const inspected = findInspectedLayer(layer, index, layers.length, validation, validatedById);
    if (layer.kind === "segmentation" && inspected && !/^u?int\d+$/.test(inspected.dtype)) {
      return `Layer ${layer.name}: segmentation layers require an integer dtype.`;
    }
    const parsedOffset = parseXyz(layer.offsetXyz);
    const offset = [parsedOffset.x, parsedOffset.y, parsedOffset.z];
    if (!offset.every((value) => Number.isInteger(value) && value >= 0)) {
      return `Layer ${layer.name}: the offset must be whole numbers of voxels, 0 or more.`;
    }
    if (index === 0 && offset.some(Boolean)) {
      return `Layer ${layer.name}: the first layer sets the dataset's extent and must have offset 0, 0, 0.`;
    }
    if (
      index > 0 &&
      inspected &&
      extent &&
      inspected.xyzShape.some((size, axis) => offset[axis] + size > extent[axis])
    ) {
      return `Layer ${layer.name}: at ${formatOffset(parsedOffset)} it does not fit inside the first layer (XYZ ${formatShape(extent)}).`;
    }
    const color = layer.color?.trim();
    if (layer.kind === "segmentation" && color && !COLOR.test(color)) {
      return `Layer ${layer.name}: the color must be written #RRGGBB, such as #f28c28.`;
    }
  }
  for (const [index, box] of boxes.entries()) {
    const error = boxProblem(box, index, names, extent);
    if (error) return error;
    names.add(box.name.trim());
  }
  return advancedError;
}

function formatShape(shape: { x: number; y: number; z: number } | [number, number, number] | null | undefined): string {
  if (!shape) return "unknown";
  if (Array.isArray(shape)) return `${shape[0]} x ${shape[1]} x ${shape[2]}`;
  return `${shape.x} x ${shape.y} x ${shape.z}`;
}

/** A layer's offset, which is a position, not a size. */
function formatOffset(offset: VoxelOffset): string {
  return `X, Y, Z ${offset.x}, ${offset.y}, ${offset.z}`;
}

/** Month/day/year as "08/21/26". */
function formatShortDate(value: string | null | undefined): string {
  if (!value) return "unknown";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  const pad = (part: number) => String(part).padStart(2, "0");
  return `${pad(date.getMonth() + 1)}/${pad(date.getDate())}/${pad(date.getFullYear() % 100)}`;
}

export default function NeuroglancerPage() {
  const location = useLocation();
  const isRouteActive = normalizePathname(location.pathname) === "/neuroglancer";
  const [activeTab, setActiveTab] = useState<TabKey>("library");
  const [config, setConfig] = useState<NeuroglancerConfig | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [configAttempt, setConfigAttempt] = useState(0);
  const [libraryRootOverride, setLibraryRootOverride] = useState<string | null>(null);
  const [libraryPickerOpen, setLibraryPickerOpen] = useState(false);
  const [datasetName, setDatasetName] = useState("FastFIB dataset");
  const [datasetDescription, setDatasetDescription] = useState("");
  const [datasetHashtags, setDatasetHashtags] = useState("");
  const [outputSlug, setOutputSlug] = useState("fastfib_dataset");
  const [includeTiffs, setIncludeTiffs] = useState(false);
  const [slugTouched, setSlugTouched] = useState(false);
  const [voxelDraft, setVoxelDraft] = useState<XyzDraft>(DEFAULT_VOXEL_DRAFT);
  const [layers, setLayers] = useState<LayerRow[]>([
    { id: "layer_raw", name: "raw", kind: "image", sourceDir: "", offsetXyz: { ...NO_OFFSET_DRAFT }, color: "" },
  ]);
  const [boxes, setBoxes] = useState<BoxRow[]>([]);
  const [validatedLayersById, setValidatedLayersById] = useState<Record<string, InspectedLayer>>({});
  const [pickerLayerId, setPickerLayerId] = useState<string | null>(null);
  // Empty until the server's defaults load; converting waits for them.
  const [chunkInput, setChunkInput] = useState("");
  const [shardInput, setShardInput] = useState("");
  const [compressor, setCompressor] = useState("");
  const [compressorLevel, setCompressorLevel] = useState("");
  const [verifySamples, setVerifySamples] = useState("");
  const {
    validation,
    run: runValidationRequest,
    fail: failValidation,
    reset: resetValidation,
  } = useValidation<NeuroglancerValidationResponse>();
  const queue = useQueuedSubmit<NeuroglancerConversionPayload, NeuroglancerConflict>(
    startNeuroglancerConversion,
    () => "Neuroglancer job queued.",
  );
  const starting = queue.busy;
  const startError = queue.error;
  const setStartError = queue.setError;
  const libraryAbortRef = useRef<AbortController | null>(null);
  const effectiveLibraryRoot = libraryRootOverride ?? config?.libraryRoot ?? "";
  const requestLibraryRoot = libraryRootOverride ?? undefined;

  const [library, setLibrary] = useState<{ loading: boolean; error: string | null; datasets: NeuroglancerManifest[] }>({
    loading: false,
    error: null,
    datasets: [],
  });
  const [libraryFilter, setLibraryFilter] = useState("");
  const [libraryHashtags, setLibraryHashtags] = useState<NeuroglancerLibraryHashtag[]>([]);
  const [unreadable, setUnreadable] = useState<NeuroglancerUnreadableDataset[]>([]);
  const [hashtagFilter, setHashtagFilter] = useState<string[]>([]);
  const [librarySort, setLibrarySort] = useState<LibrarySortKey>("name");
  const [libraryOrder, setLibraryOrder] = useState<SortOrder>("asc");
  const [openError, setOpenError] = useState<string | null>(null);
  const [selectedLayersByDataset, setSelectedLayersByDataset] = useState<Record<string, Record<string, boolean>>>({});
  const [volumeHelperByDataset, setVolumeHelperByDataset] = useState<Record<string, boolean>>({});
  const [metadataEditor, setMetadataEditor] = useState<MetadataEditorState | null>(null);
  // The dataset shown on the right; the first listed one when nothing (or a filtered-out one) is chosen.
  const [activeSlug, setActiveSlug] = useState<string | null>(null);
  const [coverMode, setCoverMode] = useState<CoverMode>("fit");
  const activeDataset = library.datasets.find((dataset) => dataset.slug === activeSlug) ?? library.datasets[0] ?? null;

  const applyAdvancedSettings = (settings: AdvancedSettings) => {
    setChunkInput(settings.chunk);
    setShardInput(settings.shard);
    setCompressor(settings.compressor);
    setCompressorLevel(settings.level);
    setVerifySamples(settings.verify);
  };
  const currentDefaults = config ? advancedDefaults(config) : null;
  const advancedIsDefault =
    !currentDefaults ||
    (chunkInput === currentDefaults.chunk &&
      shardInput === currentDefaults.shard &&
      compressor === currentDefaults.compressor &&
      compressorLevel === currentDefaults.level &&
      verifySamples === currentDefaults.verify);

  useEffect(() => {
    const controller = new AbortController();
    setConfigError(null);
    fetchNeuroglancerConfig({ signal: controller.signal })
      .then((data) => {
        if (controller.signal.aborted) return;
        setConfig(data);
        setConfigError(null);
        applyAdvancedSettings(advancedDefaults(data));
      })
      .catch((error) => {
        if (controller.signal.aborted) return;
        setConfigError(error instanceof Error ? error.message : "Unknown error");
      });
    return () => controller.abort();
  }, [configAttempt]);

  // A newer request supersedes the one in flight, whose answer is then dropped.
  const refreshLibrary = useCallback(async () => {
    libraryAbortRef.current?.abort();
    const controller = new AbortController();
    libraryAbortRef.current = controller;
    setLibrary((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const data = await fetchNeuroglancerDatasets({
        filter: libraryFilter.trim() || undefined,
        hashtags: hashtagFilter,
        libraryRoot: requestLibraryRoot,
        sort: librarySort,
        order: libraryOrder,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      setLibrary({ loading: false, error: null, datasets: data.datasets });
      setLibraryHashtags(data.hashtags);
      setUnreadable(data.unreadable);
      setSelectedLayersByDataset((prev) => {
        const next = { ...prev };
        for (const dataset of data.datasets) {
          if (next[dataset.slug]) continue;
          next[dataset.slug] = Object.fromEntries(dataset.layers.map((layer) => [layer.id, true]));
        }
        return next;
      });
    } catch (error) {
      if (controller.signal.aborted) return;
      setLibrary((prev) => ({
        ...prev,
        loading: false,
        error: error instanceof Error ? error.message : "Unknown error",
      }));
    }
  }, [hashtagFilter, libraryFilter, libraryOrder, librarySort, requestLibraryRoot]);

  useEffect(() => {
    if (!isRouteActive || activeTab !== "library") return;
    const timer = window.setTimeout(() => void refreshLibrary(), LIBRARY_FILTER_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [activeTab, isRouteActive, refreshLibrary]);

  const parsedVoxel = useMemo(() => parseXyz(voxelDraft), [voxelDraft]);
  const parsedChunk = useMemo(() => parseShapeInput(chunkInput), [chunkInput]);
  const parsedShard = useMemo(() => parseShapeInput(shardInput), [shardInput]);
  // Without compression the level has no meaning: it is neither shown, checked nor sent.
  const compressed = compressor !== "none";
  const parsedCompressorLevel = useMemo(() => parseIntegerInput(compressorLevel, 0, 9), [compressorLevel]);
  const parsedVerifySamples = useMemo(() => parseIntegerInput(verifySamples, 0, 1000), [verifySamples]);
  const advancedError = useMemo(
    () =>
      config
        ? advancedSettingsError(parsedChunk, parsedShard, compressed, parsedCompressorLevel, parsedVerifySamples)
        : (configError ?? "Loading the conversion defaults…"),
    [compressed, config, configError, parsedChunk, parsedCompressorLevel, parsedShard, parsedVerifySamples],
  );
  const formError = useMemo(
    () =>
      cheapConversionError(
        datasetName,
        outputSlug,
        parsedVoxel,
        layers,
        boxes,
        advancedError,
        validation.data,
        validatedLayersById,
      ),
    [advancedError, boxes, datasetName, layers, outputSlug, parsedVoxel, validatedLayersById, validation.data],
  );

  const conversionPayload = useCallback(
    (): NeuroglancerConversionPayload => ({
      datasetName,
      outputSlug,
      voxelSizeNmXyz: parsedVoxel,
      layers: layers.map(({ name, kind, sourceDir, offsetXyz, color }) => ({
        name,
        kind,
        sourceDir,
        offsetXyz: parseXyz(offsetXyz),
        color,
      })),
      boxes: boxes.map(({ name, offsetXyz, sizeXyz }) => ({
        name,
        offsetXyz: parseXyz(offsetXyz),
        sizeXyz: parseXyz(sizeXyz),
      })),
      libraryRoot: requestLibraryRoot,
      overwrite: false,
      chunkShapeZyx: parsedChunk ?? undefined,
      shardShapeZyx: parsedShard ?? undefined,
      compressor,
      compressorLevel: compressed ? (parsedCompressorLevel ?? undefined) : undefined,
      verifySamples: parsedVerifySamples ?? undefined,
      description: datasetDescription,
      hashtags: parseHashtagInput(datasetHashtags),
      includeTiffs,
    }),
    [
      boxes,
      includeTiffs,
      compressed,
      compressor,
      datasetDescription,
      datasetHashtags,
      datasetName,
      layers,
      outputSlug,
      parsedChunk,
      parsedCompressorLevel,
      parsedShard,
      parsedVerifySamples,
      parsedVoxel,
      requestLibraryRoot,
    ],
  );

  const hasMissingLayerPath = layers.some((layer) => layer.sourceDir.trim().length === 0);
  // Metadata edits keep the validation; changing the sources drops it.
  const validationPassed = Boolean(validation.data?.valid);

  const invalidateValidation = () => {
    resetValidation();
    setValidatedLayersById({});
    setStartError(null);
  };

  const pickerLayer = useMemo(
    () => layers.find((layer) => layer.id === pickerLayerId) ?? null,
    [layers, pickerLayerId],
  );

  const runValidation = async () => {
    setStartError(null);
    if (hasMissingLayerPath) {
      setValidatedLayersById({});
      failValidation("Choose a source directory for every layer.");
      return;
    }
    if (advancedError) {
      setValidatedLayersById({});
      failValidation(advancedError);
      return;
    }
    const submittedLayerIds = layers.map((layer) => layer.id);
    await runValidationRequest(
      (signal) => validateNeuroglancerConversion(conversionPayload(), { signal }),
      (data) => {
        const nextById: Record<string, InspectedLayer> = {};
        if (data.layers.length > 0) {
          for (let i = 0; i < Math.min(submittedLayerIds.length, data.layers.length); i += 1) {
            nextById[submittedLayerIds[i]] = data.layers[i];
          }
        }
        setValidatedLayersById(nextById);
      },
    );
  };

  const startConversion = () => {
    if (formError) {
      setStartError(formError);
      return;
    }
    void queue.submit({ ...conversionPayload(), validationId: validation.data?.validationId ?? undefined });
  };

  const openDataset = useCallback(
    async (dataset: NeuroglancerManifest) => {
      setOpenError(null);
      const selected = selectedLayersByDataset[dataset.slug] ?? {};
      const layerIds = dataset.layers.filter((layer) => selected[layer.id] !== false).map((layer) => layer.id);
      const boxIds = (dataset.boxes ?? []).filter((box) => selected[box.id] !== false).map((box) => box.id);
      const hasSegmentationLayer = dataset.layers.some((layer) => layer.kind === "segmentation");
      if (layerIds.length === 0) {
        setOpenError("Select at least one layer to open.");
        return;
      }
      const tab = window.open("about:blank", "_blank");
      try {
        const data = await openNeuroglancerDataset({
          datasetId: dataset.slug,
          layerIds: [...layerIds, ...boxIds],
          libraryRoot: requestLibraryRoot,
          includeSegmentationVolume: hasSegmentationLayer ? (volumeHelperByDataset[dataset.slug] ?? true) : false,
          publicBaseUrl: window.location.origin,
        });
        if (tab) {
          tab.opener = null;
          tab.location.href = data.url;
        } else {
          window.location.href = data.url;
        }
      } catch (error) {
        if (tab) tab.close();
        setOpenError(error instanceof Error ? error.message : "Unknown error");
      }
    },
    [requestLibraryRoot, selectedLayersByDataset, volumeHelperByDataset],
  );

  const saveMetadata = useCallback(async () => {
    if (!metadataEditor || metadataEditor.saving) return;
    const { dataset } = metadataEditor;
    const hashtags = parseHashtagInput(metadataEditor.hashtags);
    setMetadataEditor((prev) => (prev ? { ...prev, saving: true, error: null } : prev));
    try {
      let updated = dataset;
      if (metadataEditor.description !== dataset.description) {
        updated = await updateNeuroglancerDatasetDescription({
          datasetId: dataset.slug,
          description: metadataEditor.description,
          libraryRoot: requestLibraryRoot,
        });
      }
      if (hashtags.join(" ") !== dataset.hashtags.join(" ")) {
        updated = await updateNeuroglancerDatasetHashtags({
          datasetId: dataset.slug,
          hashtags,
          libraryRoot: requestLibraryRoot,
        });
      }
      setLibrary((prev) => ({
        ...prev,
        datasets: prev.datasets.map((item) => (item.slug === updated.slug ? updated : item)),
      }));
      setMetadataEditor(null);
      void refreshLibrary();
    } catch (error) {
      setMetadataEditor((prev) =>
        prev ? { ...prev, saving: false, error: error instanceof Error ? error.message : "Unknown error" } : prev,
      );
    }
  }, [metadataEditor, refreshLibrary, requestLibraryRoot]);

  return (
    <Page title="Neuroglancer" wide>
      <div className={styles.topBar}>
        <SegmentedControl
          value={activeTab}
          label="Neuroglancer workflow"
          options={[
            { value: "convert", label: "Convert", explanation: "Convert TIFF stacks into a Neuroglancer dataset." },
            { value: "library", label: "Library", explanation: "Browse and open converted datasets." },
          ]}
          onChange={setActiveTab}
        />
        <Tooltip content="Folder that stores converted Neuroglancer datasets." block>
          <div className={styles.rootControl}>
            <span className={styles.rootLabel}>Default folder</span>
            <PathDisplay value={effectiveLibraryRoot} emptyLabel="Loading" className={styles.rootPath} />
            <Button variant="secondary" onClick={() => setLibraryPickerOpen(true)}>
              Change
            </Button>
          </div>
        </Tooltip>
      </div>

      {configError ? (
        <Alert tone="danger" role="alert">
          <div className={workflowStyles.alertWithAction}>
            <span>The conversion defaults could not be loaded, so converting is unavailable: {configError}</span>
            <Button variant="secondary" size="compact" onClick={() => setConfigAttempt((n) => n + 1)}>
              Retry
            </Button>
          </div>
        </Alert>
      ) : null}

      {activeTab === "convert" ? (
        <>
          <Panel title="Convert TIFF stacks" className={styles.panel} aria-label="Convert TIFF stacks">
            <div className={styles.section}>
              <div className={styles.datasetRow}>
                <Field
                  label="Dataset name"
                  className={styles.nameField}
                  explanation="Human-readable name shown in the dataset library."
                >
                  <TextInput
                    value={datasetName}
                    onChange={(event) => {
                      const next = event.target.value;
                      setDatasetName(next);
                      if (!slugTouched) setOutputSlug(slugifyLocal(next));
                      setStartError(null);
                    }}
                  />
                </Field>
                <Field
                  label="Save name"
                  className={styles.nameField}
                  explanation="Folder-safe name used to store this dataset."
                >
                  <TextInput
                    value={outputSlug}
                    onChange={(event) => {
                      setSlugTouched(true);
                      setOutputSlug(event.target.value);
                      setStartError(null);
                    }}
                  />
                </Field>
                {(["x", "y", "z"] as const).map((axis) => (
                  <Field
                    key={axis}
                    label={`Voxel ${axis.toUpperCase()}`}
                    unit="nm"
                    className={styles.voxelField}
                    explanation={`Physical size of one voxel along the ${axis.toUpperCase()} axis.`}
                  >
                    <NumberInput
                      min={0.0001}
                      step="any"
                      value={voxelDraft[axis]}
                      onChange={(event) => {
                        setVoxelDraft((prev) => ({ ...prev, [axis]: event.target.value }));
                        setStartError(null);
                      }}
                    />
                  </Field>
                ))}
              </div>
              <Field
                label="Description (Markdown)"
                explanation="Optional notes shown with this dataset in the library. Basic Markdown formatting is supported."
              >
                <TextArea
                  className={styles.convertDescription}
                  value={datasetDescription}
                  maxLength={DESCRIPTION_MAX_LENGTH}
                  rows={4}
                  onChange={(event) => {
                    setDatasetDescription(event.target.value);
                    setStartError(null);
                  }}
                />
              </Field>
              <Field label="Hashtags" explanation="Space-separated tags used to organize this dataset in the library.">
                <TextInput
                  value={datasetHashtags}
                  onChange={(event) => {
                    setDatasetHashtags(event.target.value);
                    setStartError(null);
                  }}
                />
              </Field>
              <Checkbox
                label="Include TIFFs"
                explanation={`Also copy each layer's source TIFF files, with their names, into ${outputSlug || "<save name>"}_tiff/<layer>/ next to the dataset. Off: no TIFF folder.`}
                checked={includeTiffs}
                onChange={(event) => {
                  setIncludeTiffs(event.target.checked);
                  setStartError(null);
                }}
              />
            </div>

            <div className={styles.section}>
              <div className={styles.layerHeader}>
                <div className={styles.sectionTitle}>Layers</div>
                <Button
                  variant="secondary"
                  onClick={() => {
                    setLayers((prev) => [
                      ...prev,
                      {
                        id: createId("layer"),
                        name: `layer_${prev.length + 1}`,
                        kind: "image",
                        sourceDir: "",
                        offsetXyz: { ...NO_OFFSET_DRAFT },
                        color: "",
                      },
                    ]);
                    invalidateValidation();
                  }}
                >
                  Add layer
                </Button>
              </div>

              <div className={styles.layerList}>
                {layers.map((layer, index) => (
                  <div key={layer.id} className={styles.layerRow}>
                    <Field label="Name" explanation="Name shown for this layer in Neuroglancer.">
                      <TextInput
                        value={layer.name}
                        onChange={(event) => {
                          const next = event.target.value;
                          setLayers((prev) =>
                            prev.map((item) => (item.id === layer.id ? { ...item, name: next } : item)),
                          );
                          setStartError(null);
                        }}
                      />
                    </Field>
                    <Field label="Type" explanation="Use image for intensity data or segmentation for integer labels.">
                      <Select
                        value={layer.kind}
                        onChange={(event) => {
                          const next = event.target.value as NeuroglancerLayerKind;
                          setLayers((prev) =>
                            prev.map((item) => (item.id === layer.id ? { ...item, kind: next } : item)),
                          );
                          setStartError(null);
                        }}
                      >
                        <option value="image">image</option>
                        <option value="segmentation">segmentation</option>
                      </Select>
                    </Field>
                    <Button
                      variant="secondary"
                      className={styles.chooseButton}
                      title="Choose the TIFF directory used for this layer."
                      onClick={() => setPickerLayerId(layer.id)}
                    >
                      Choose
                    </Button>
                    <PathDisplay value={layer.sourceDir} className={styles.path} />
                    <Button
                      variant="quiet"
                      disabled={!layer.sourceDir}
                      onClick={() => {
                        setLayers((prev) =>
                          prev.map((item) => (item.id === layer.id ? { ...item, sourceDir: "" } : item)),
                        );
                        invalidateValidation();
                      }}
                    >
                      Clear
                    </Button>
                    <div className={styles.layerActions}>
                      <IconButton
                        label={`Move layer up ${layer.name}`}
                        variant="quiet"
                        size="compact"
                        disabled={index === 0}
                        onClick={() => {
                          setLayers((prev) => {
                            const next = [...prev];
                            [next[index - 1], next[index]] = [next[index], next[index - 1]];
                            return next;
                          });
                          setStartError(null);
                        }}
                      >
                        ↑
                      </IconButton>
                      <IconButton
                        label={`Move layer down ${layer.name}`}
                        variant="quiet"
                        size="compact"
                        disabled={index === layers.length - 1}
                        onClick={() => {
                          setLayers((prev) => {
                            const next = [...prev];
                            [next[index + 1], next[index]] = [next[index], next[index + 1]];
                            return next;
                          });
                          setStartError(null);
                        }}
                      >
                        ↓
                      </IconButton>
                      <IconButton
                        label={`Remove layer ${layer.name}`}
                        variant="quiet"
                        size="compact"
                        disabled={layers.length <= 1}
                        onClick={() => {
                          setLayers((prev) => prev.filter((item) => item.id !== layer.id));
                          invalidateValidation();
                        }}
                      >
                        <TrashIcon />
                      </IconButton>
                    </div>
                    <div className={styles.layerOffset}>
                      {AXES.map((axis) => (
                        <Field
                          key={axis}
                          label={`Offset ${axis.toUpperCase()}`}
                          unit="voxels"
                          className={styles.offsetField}
                          explanation={`Where this layer's first voxel sits inside the first layer, along ${axis.toUpperCase()}. The first layer is at 0 and sets the dataset's extent; a smaller layer, such as a crop, can be placed inside it.`}
                        >
                          <NumberInput
                            min={0}
                            step={1}
                            value={layer.offsetXyz[axis]}
                            onChange={(event) => {
                              const next = event.target.value;
                              setLayers((prev) =>
                                prev.map((item) =>
                                  item.id === layer.id
                                    ? { ...item, offsetXyz: { ...item.offsetXyz, [axis]: next } }
                                    : item,
                                ),
                              );
                              setStartError(null);
                            }}
                          />
                        </Field>
                      ))}
                      {layer.kind === "segmentation" ? (
                        <LayerColorField
                          layerName={layer.name}
                          value={layer.color ?? ""}
                          onChange={(next) => {
                            setLayers((prev) =>
                              prev.map((item) => (item.id === layer.id ? { ...item, color: next } : item)),
                            );
                            setStartError(null);
                          }}
                        />
                      ) : null}
                    </div>
                  </div>
                ))}
              </div>

              <div className={styles.layerHeader}>
                <div className={styles.sectionTitle}>Boxes</div>
                <Tooltip content="Mark a region with a labelled box that holds no data, such as where a crop was cut. It opens in Neuroglancer as an annotation.">
                  <Button
                    variant="secondary"
                    onClick={() => {
                      setBoxes((prev) => [
                        ...prev,
                        {
                          id: createId("box"),
                          name: `box_${prev.length + 1}`,
                          offsetXyz: { ...NO_OFFSET_DRAFT },
                          sizeXyz: { ...DEFAULT_BOX_SIZE_DRAFT },
                        },
                      ]);
                      setStartError(null);
                    }}
                  >
                    Add box
                  </Button>
                </Tooltip>
              </div>
              {boxes.length > 0 ? (
                <div className={styles.layerList}>
                  {boxes.map((box) => (
                    <div key={box.id} className={styles.boxRow}>
                      <Field label="Name" explanation="Name shown for this box in Neuroglancer.">
                        <TextInput
                          value={box.name}
                          onChange={(event) => {
                            const next = event.target.value;
                            setBoxes((prev) =>
                              prev.map((item) => (item.id === box.id ? { ...item, name: next } : item)),
                            );
                            setStartError(null);
                          }}
                        />
                      </Field>
                      {(["offsetXyz", "sizeXyz"] as const).flatMap((part) =>
                        AXES.map((axis) => (
                          <Field
                            key={`${part}-${axis}`}
                            label={`${part === "offsetXyz" ? "Offset" : "Size"} ${axis.toUpperCase()}`}
                            unit="voxels"
                            className={styles.offsetField}
                            explanation={
                              part === "offsetXyz"
                                ? `Where the box's first voxel sits inside the first layer, along ${axis.toUpperCase()}.`
                                : `The box's size along ${axis.toUpperCase()}; it must fit inside the first layer.`
                            }
                          >
                            <NumberInput
                              min={part === "offsetXyz" ? 0 : 1}
                              step={1}
                              value={box[part][axis]}
                              onChange={(event) => {
                                const next = event.target.value;
                                setBoxes((prev) =>
                                  prev.map((item) =>
                                    item.id === box.id ? { ...item, [part]: { ...item[part], [axis]: next } } : item,
                                  ),
                                );
                                setStartError(null);
                              }}
                            />
                          </Field>
                        )),
                      )}
                      <IconButton
                        label={`Remove box ${box.name}`}
                        variant="quiet"
                        size="compact"
                        className={styles.boxRemove}
                        onClick={() => {
                          setBoxes((prev) => prev.filter((item) => item.id !== box.id));
                          setStartError(null);
                        }}
                      >
                        <TrashIcon />
                      </IconButton>
                    </div>
                  ))}
                </div>
              ) : null}

              <ActionBar>
                <Button
                  variant="secondary"
                  busy={validation.loading}
                  disabled={hasMissingLayerPath || Boolean(advancedError)}
                  onClick={() => void runValidation()}
                >
                  Validate
                </Button>
              </ActionBar>
              {config && formError && !validation.error ? (
                <Alert tone="danger" role="alert">
                  {formError}
                </Alert>
              ) : null}
              {validation.error ? (
                <Alert tone="danger" role="alert">
                  {validation.error}
                </Alert>
              ) : null}
              {validation.data ? (
                <ValidationResult
                  data={validation.data}
                  layers={layers}
                  boxes={boxes}
                  validatedById={validatedLayersById}
                />
              ) : null}
            </div>

            <AdvancedOptions
              isDefault={advancedIsDefault}
              onRestoreDefaults={() => {
                if (config) {
                  applyAdvancedSettings(advancedDefaults(config));
                  setStartError(null);
                }
              }}
            >
              <div className={styles.advancedGrid}>
                <Field
                  label="Chunk ZYX"
                  explanation="Voxel dimensions of each compressed chunk, written in Z, Y, X order."
                >
                  <TextInput
                    value={chunkInput}
                    onChange={(event) => {
                      setChunkInput(event.target.value);
                      setStartError(null);
                    }}
                  />
                </Field>
                <Field
                  label="Shard ZYX"
                  explanation="Voxel dimensions grouped into each storage shard, written in Z, Y, X order."
                >
                  <TextInput
                    value={shardInput}
                    onChange={(event) => {
                      setShardInput(event.target.value);
                      setStartError(null);
                    }}
                  />
                </Field>
                <Field label="Compressor" explanation="Compression used for stored voxel chunks.">
                  <Select
                    value={compressor}
                    onChange={(event) => {
                      setCompressor(event.target.value);
                      setStartError(null);
                    }}
                  >
                    <option value="zstd">zstd</option>
                    <option value="none">none</option>
                  </Select>
                </Field>
                {compressed ? (
                  <Field
                    label="Compression level"
                    explanation="Compression strength. Higher values may be smaller but slower."
                  >
                    <NumberInput
                      min={0}
                      max={9}
                      value={compressorLevel}
                      onChange={(event) => {
                        setCompressorLevel(event.target.value);
                        setStartError(null);
                      }}
                    />
                  </Field>
                ) : null}
                <Field
                  label="Verify samples"
                  explanation="Number of converted chunks sampled and checked after writing."
                >
                  <NumberInput
                    min={0}
                    value={verifySamples}
                    onChange={(event) => {
                      setVerifySamples(event.target.value);
                      setStartError(null);
                    }}
                  />
                </Field>
              </div>
            </AdvancedOptions>
          </Panel>
          {startError ? (
            <Alert tone="danger" role="alert">
              {startError}
            </Alert>
          ) : null}
          {queue.message ? (
            <Alert tone="success" role="status">
              {queue.message}
            </Alert>
          ) : null}
          <ActionBar align="center">
            <Button
              variant="primary"
              busy={starting}
              disabled={validation.loading || Boolean(formError) || !validationPassed}
              onClick={startConversion}
            >
              Convert
            </Button>
          </ActionBar>
        </>
      ) : (
        <Panel title="Dataset library" className={styles.panel} aria-label="Neuroglancer dataset library">
          <div className={styles.libraryToolbar}>
            <Field
              label="Filter"
              explanation="Show only datasets whose name, save name, description, layers or hashtags contain this text."
              className={styles.searchField}
            >
              <TextInput value={libraryFilter} onChange={(event) => setLibraryFilter(event.target.value)} />
            </Field>
            <div className={styles.sortControls}>
              <Field label="Sort by" explanation="Choose how datasets are ordered in the library.">
                <Select value={librarySort} onChange={(event) => setLibrarySort(event.target.value as LibrarySortKey)}>
                  <option value="name">Name</option>
                  <option value="updated">Modified</option>
                </Select>
              </Field>
              <IconButton
                label={libraryOrder === "asc" ? "Sort descending" : "Sort ascending"}
                variant="secondary"
                onClick={() => setLibraryOrder((prev) => (prev === "asc" ? "desc" : "asc"))}
              >
                {libraryOrder === "asc" ? "↑" : "↓"}
              </IconButton>
            </div>
            <Button variant="secondary" busy={library.loading} onClick={() => void refreshLibrary()}>
              Refresh
            </Button>
          </div>

          <HashtagFilter
            hashtags={libraryHashtags}
            selected={hashtagFilter}
            onToggle={(tag) =>
              setHashtagFilter((prev) =>
                prev.some((item) => item.toLowerCase() === tag.toLowerCase())
                  ? prev.filter((item) => item.toLowerCase() !== tag.toLowerCase())
                  : [...prev, tag],
              )
            }
            onClear={() => setHashtagFilter([])}
          />

          {openError ? (
            <Alert tone="danger" role="alert">
              {openError}
            </Alert>
          ) : null}
          {library.error ? (
            <Alert tone="danger" role="alert">
              {library.error}
            </Alert>
          ) : null}
          {unreadable.length > 0 ? (
            <Alert tone="danger" role="alert">
              {unreadable.length === 1
                ? "1 dataset could not be read:"
                : `${unreadable.length} datasets could not be read:`}
              <ul aria-label="Unreadable datasets">
                {unreadable.map((item) => (
                  <li key={item.datasetId}>
                    <code>{item.path}</code>: {item.error}
                  </li>
                ))}
              </ul>
            </Alert>
          ) : null}
          {!library.loading && library.datasets.length === 0 ? <EmptyState>No datasets found</EmptyState> : null}

          {activeDataset ? (
            <div className={styles.libraryLayout}>
              <ul className={styles.datasetList} aria-label="Datasets">
                {library.datasets.map((dataset) => (
                  <li key={dataset.slug}>
                    <button
                      type="button"
                      className={styles.datasetButton}
                      aria-current={dataset.slug === activeDataset.slug ? "true" : undefined}
                      onClick={() => setActiveSlug(dataset.slug)}
                    >
                      <span className={styles.datasetButtonName}>{dataset.display_name}</span>
                      <time className={styles.datasetButtonDate} dateTime={dataset.updated_at}>
                        {formatShortDate(dataset.updated_at)}
                      </time>
                      {dataset.status === "ready" ? null : (
                        <span className={styles.datasetButtonStatus}>
                          <Badge tone="danger">{dataset.status}</Badge>
                        </span>
                      )}
                    </button>
                  </li>
                ))}
              </ul>
              <DatasetDetail
                key={activeDataset.slug}
                dataset={activeDataset}
                libraryRoot={requestLibraryRoot}
                coverMode={coverMode}
                onCoverModeChange={setCoverMode}
                selectedLayers={selectedLayersByDataset[activeDataset.slug] ?? {}}
                onToggleLayer={(layerId, checked) =>
                  setSelectedLayersByDataset((prev) => ({
                    ...prev,
                    [activeDataset.slug]: { ...(prev[activeDataset.slug] ?? {}), [layerId]: checked },
                  }))
                }
                volumeHelper={volumeHelperByDataset[activeDataset.slug] ?? true}
                onVolumeHelperChange={(checked) =>
                  setVolumeHelperByDataset((prev) => ({ ...prev, [activeDataset.slug]: checked }))
                }
                onEdit={() =>
                  setMetadataEditor({
                    dataset: activeDataset,
                    description: activeDataset.description,
                    hashtags: activeDataset.hashtags.join(" "),
                    saving: false,
                    error: null,
                  })
                }
                onOpen={() => void openDataset(activeDataset)}
              />
            </div>
          ) : null}
        </Panel>
      )}

      <ServerDirectoryPicker
        open={libraryPickerOpen}
        title="Choose Neuroglancer folder"
        initialPath={effectiveLibraryRoot || null}
        onClose={() => setLibraryPickerOpen(false)}
        onSelect={(path) => {
          setLibraryRootOverride(path === config?.libraryRoot ? null : path);
          setStartError(null);
          setLibraryPickerOpen(false);
        }}
      />

      <ServerDirectoryPicker
        open={pickerLayerId !== null}
        title={`Choose source directory${pickerLayer ? ` for ${pickerLayer.name}` : ""}`}
        initialPath={pickerLayer?.sourceDir || null}
        onClose={() => setPickerLayerId(null)}
        onSelect={(path) => {
          if (!pickerLayerId) return;
          setLayers((prev) =>
            prev.map((layer) => (layer.id === pickerLayerId ? { ...layer, sourceDir: path } : layer)),
          );
          setPickerLayerId(null);
          invalidateValidation();
        }}
      />

      <Dialog
        open={metadataEditor !== null}
        title="Edit description and hashtags"
        onClose={() => {
          if (!metadataEditor?.saving) setMetadataEditor(null);
        }}
        footer={
          <>
            <Button
              variant="secondary"
              disabled={metadataEditor?.saving ?? false}
              onClick={() => setMetadataEditor(null)}
            >
              Cancel
            </Button>
            <Button variant="primary" busy={metadataEditor?.saving ?? false} onClick={() => void saveMetadata()}>
              Save
            </Button>
          </>
        }
      >
        {metadataEditor ? (
          <div className={styles.metadataEditor}>
            <Field
              label="Description (Markdown)"
              explanation="Optional notes shown with this dataset. Basic Markdown formatting is supported."
            >
              <TextArea
                className={styles.descriptionTextarea}
                value={metadataEditor.description}
                maxLength={DESCRIPTION_MAX_LENGTH}
                rows={9}
                autoFocus
                onChange={(event) =>
                  setMetadataEditor((prev) => (prev ? { ...prev, description: event.target.value, error: null } : prev))
                }
              />
            </Field>
            <div className={styles.characterCount}>
              <span>
                {metadataEditor.description.length.toLocaleString()} / {DESCRIPTION_MAX_LENGTH.toLocaleString()}
              </span>
            </div>
            <Field label="Hashtags" explanation="Space-separated tags used to organize this dataset.">
              <TextInput
                value={metadataEditor.hashtags}
                onChange={(event) =>
                  setMetadataEditor((prev) => (prev ? { ...prev, hashtags: event.target.value, error: null } : prev))
                }
              />
            </Field>
            {metadataEditor.error ? (
              <Alert tone="danger" role="alert">
                {metadataEditor.error}
              </Alert>
            ) : null}
          </div>
        ) : null}
      </Dialog>

      <OverwriteDialog
        open={queue.conflicts !== null}
        paths={(queue.conflicts ?? []).map((conflict) => conflict.outputDir)}
        busy={starting}
        onCancel={queue.cancelOverwrite}
        onConfirm={queue.confirmOverwrite}
      />
    </Page>
  );
}

const LAYER_GROUPS: Array<{ kind: NeuroglancerLayerKind; title: string }> = [
  { kind: "image", title: "Images" },
  { kind: "segmentation", title: "Segmentations" },
];

/** Voxel size as "5x5x10nm". */
function formatVoxelSize(voxel: VoxelSizeNm): string {
  return `${voxel.x}x${voxel.y}x${voxel.z}nm`;
}

function DatasetDetail({
  dataset,
  libraryRoot,
  coverMode,
  onCoverModeChange,
  selectedLayers,
  onToggleLayer,
  volumeHelper,
  onVolumeHelperChange,
  onEdit,
  onOpen,
}: {
  dataset: NeuroglancerManifest;
  libraryRoot: string | undefined;
  coverMode: CoverMode;
  onCoverModeChange: (mode: CoverMode) => void;
  selectedLayers: Record<string, boolean>;
  onToggleLayer: (layerId: string, checked: boolean) => void;
  volumeHelper: boolean;
  onVolumeHelperChange: (checked: boolean) => void;
  /** Edit the description and hashtags. */
  onEdit: () => void;
  onOpen: () => void;
}) {
  const ready = dataset.status === "ready";
  const { hashtags, description } = dataset;
  const hasSelectedLayers = dataset.layers.some((layer) => selectedLayers[layer.id] !== false);
  const hasSegmentationLayer = dataset.layers.some((layer) => layer.kind === "segmentation");
  // Image layers with a cover; segmentation covers are label IDs rendered as grey, not a picture.
  const previews = dataset.layers.flatMap((layer) => {
    const cover = dataset.cover_images.find((item) => item.layer_id === layer.id);
    return layer.kind === "image" && cover
      ? [{ id: layer.id, name: layer.name, url: neuroglancerDataUrl(dataset.slug, cover.relative_path, libraryRoot) }]
      : [];
  });
  // Start on the second image layer when there are several: usually the denoised one.
  const [previewIndex, setPreviewIndex] = useState(previews.length > 1 ? 1 : 0);
  const [failedPreviews, setFailedPreviews] = useState<string[]>([]);
  const preview = previews[previewIndex] ?? null;
  const showPreview = (delta: number) =>
    setPreviewIndex((index) => (index + delta + previews.length) % previews.length);
  return (
    <section className={styles.datasetDetail} aria-label={dataset.display_name} data-status={dataset.status}>
      <div className={styles.detailIntro}>
        <div className={styles.detailSummary}>
          <header className={styles.detailHeader}>
            <div className={styles.detailTitleRow}>
              <h2 className={styles.detailTitle}>{dataset.display_name}</h2>
              {ready ? null : <Badge tone="danger">{dataset.status}</Badge>}
            </div>
            <p className={styles.detailSubtitle}>
              {formatVoxelSize(dataset.voxel_size_nm_xyz)} - {formatShape(dataset.shape_xyz)} voxels
            </p>
          </header>
          {dataset.error ? (
            <Alert tone="danger" role="alert">
              {dataset.error}
            </Alert>
          ) : null}

          <div className={styles.detailDescription}>
            <div className={styles.subheadingRow}>
              <h3 className={styles.subheading}>Description</h3>
              <IconButton label="Edit description and hashtags" variant="quiet" size="compact" onClick={onEdit}>
                <span className={styles.glyph} aria-hidden="true">
                  ✎
                </span>
              </IconButton>
            </div>
            {description ? (
              <div className={styles.descriptionMarkdown} aria-label={`${dataset.display_name} description`}>
                <Suspense fallback={<span className={styles.detailPlaceholder}>Loading the description…</span>}>
                  <ReactMarkdown>{description}</ReactMarkdown>
                </Suspense>
              </div>
            ) : (
              <span className={styles.detailPlaceholder}>No description</span>
            )}
            <div className={styles.hashtagChips} aria-label={`${dataset.display_name} hashtags`}>
              {dataset.voxel_hashtag ? (
                <span className={styles.voxelTag}>
                  <Badge>{dataset.voxel_hashtag}</Badge>
                </span>
              ) : null}
              {hashtags.map((tag) => (
                <Badge key={tag}>{tag}</Badge>
              ))}
            </div>
          </div>
        </div>

        <div className={styles.coverColumn}>
          {preview && !failedPreviews.includes(preview.id) ? (
            <a
              className={styles.cover}
              data-mode={coverMode}
              href={preview.url}
              target="_blank"
              rel="noopener noreferrer"
              aria-label={`Open the ${preview.name} preview image`}
            >
              <img
                key={preview.id}
                src={preview.url}
                alt={`${preview.name} preview`}
                onError={() => setFailedPreviews((prev) => [...prev, preview.id])}
              />
              <span className={styles.coverLabel}>
                {preview.name}
                {previews.length > 2 ? ` · ${previewIndex + 1}/${previews.length}` : ""}
              </span>
            </a>
          ) : (
            <div className={cx(styles.cover, styles.coverEmpty)}>
              No preview
              {preview ? <span className={styles.coverLabel}>{preview.name}</span> : null}
            </div>
          )}
          {preview ? (
            <div className={styles.coverControls}>
              {previews.length > 1 ? (
                <IconButton
                  label="Previous layer preview"
                  variant="quiet"
                  size="compact"
                  onClick={() => showPreview(-1)}
                >
                  <span className={styles.glyph} aria-hidden="true">
                    ‹
                  </span>
                </IconButton>
              ) : null}
              <SegmentedControl
                value={coverMode}
                label="Preview image framing"
                tooltipAlign="right"
                onChange={onCoverModeChange}
                options={[
                  { value: "fit", label: "Fit", explanation: "Zoom in so the image fills the frame." },
                  { value: "full", label: "Full", explanation: "Show the whole image." },
                ]}
              />
              {previews.length > 1 ? (
                <IconButton label="Next layer preview" variant="quiet" size="compact" onClick={() => showPreview(1)}>
                  <span className={styles.glyph} aria-hidden="true">
                    ›
                  </span>
                </IconButton>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>

      <h3 className={styles.subheading}>Volumes</h3>
      <div className={styles.volumeGroups}>
        {LAYER_GROUPS.map(({ kind, title }) => {
          const layers = dataset.layers.filter((layer) => layer.kind === kind);
          if (layers.length === 0) return null;
          return (
            <fieldset key={kind} className={styles.volumeGroup}>
              <legend className={styles.volumeGroupLegend}>{title}</legend>
              {layers.map((layer) => (
                <Checkbox
                  key={layer.id}
                  className={styles.volumeOption}
                  label={layer.name}
                  explanation={
                    `Include the ${layer.name} layer when this dataset opens.` +
                    (layer.offset_xyz && Object.values(layer.offset_xyz).some(Boolean)
                      ? ` It covers XYZ ${formatShape(layer.shape_xyz)} voxels, placed at ${formatOffset(layer.offset_xyz)}.`
                      : "") +
                    (layer.rendering?.color ? ` Its labels are shown in ${layer.rendering.color}.` : "")
                  }
                  checked={selectedLayers[layer.id] !== false}
                  onChange={(event) => onToggleLayer(layer.id, event.target.checked)}
                />
              ))}
            </fieldset>
          );
        })}
        {dataset.boxes?.length ? (
          <fieldset className={styles.volumeGroup}>
            <legend className={styles.volumeGroupLegend}>Boxes</legend>
            {dataset.boxes.map((box) => (
              <Checkbox
                key={box.id}
                className={styles.volumeOption}
                label={box.name}
                explanation={`Show the ${box.name} box, which holds no data, when this dataset opens. It marks XYZ ${formatShape(box.shape_xyz)} voxels at ${formatOffset(box.offset_xyz)}.`}
                checked={selectedLayers[box.id] !== false}
                onChange={(event) => onToggleLayer(box.id, event.target.checked)}
              />
            ))}
          </fieldset>
        ) : null}
      </div>

      <div className={styles.detailActions}>
        {hasSegmentationLayer ? (
          <Checkbox
            label="Segmentation 3D helper"
            explanation="Add a 3D rendering helper when opening segmentation layers."
            checked={volumeHelper}
            onChange={(event) => onVolumeHelperChange(event.target.checked)}
          />
        ) : null}
        <Button variant="primary" disabled={!ready || !hasSelectedLayers} onClick={onOpen}>
          Open in Neuroglancer
        </Button>
      </div>
    </section>
  );
}

function TrashIcon() {
  return (
    <svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true" focusable="false">
      <path
        d="M4 7h16M10 11v6M14 11v6M5.5 7l1 12.5A1.5 1.5 0 0 0 8 21h8a1.5 1.5 0 0 0 1.5-1.5L18.5 7M9 7V4.5A1.5 1.5 0 0 1 10.5 3h3A1.5 1.5 0 0 1 15 4.5V7"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.9"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Each layer as the server inspected it; a layer it did not get to (validation stopped earlier) is not valid. */
function ValidationResult({
  data,
  layers,
  boxes,
  validatedById,
}: {
  data: NeuroglancerValidationResponse;
  layers: LayerRow[];
  boxes: BoxRow[];
  validatedById: Record<string, InspectedLayer>;
}) {
  const extent =
    (layers[0] ? findInspectedLayer(layers[0], 0, layers.length, data, validatedById)?.xyzShape : undefined) ??
    data.xyzShape ??
    undefined;
  const layerNames = new Set(layers.map((layer) => layer.name.trim()).filter(Boolean));
  const seenBoxNames = new Set<string>(layerNames);

  return (
    <ValidationSummary
      valid={data.valid}
      title="Conversion validation"
      reasons={data.reasons}
      items={[
        ...layers.map((layer, index) => {
          const inspected = findInspectedLayer(layer, index, layers.length, data, validatedById);
          const parsedOffset = parseXyz(layer.offsetXyz);
          const hasNonZeroOffset =
            Number.isFinite(parsedOffset.x) &&
            Number.isFinite(parsedOffset.y) &&
            Number.isFinite(parsedOffset.z) &&
            Object.values(parsedOffset).some(Boolean);
          return {
            key: layer.id,
            title: layer.name,
            valid: inspected !== undefined,
            path: layer.sourceDir,
            meta: inspected ? (
              <>
                <span>{layer.kind}</span>
                <span>XYZ {formatShape(inspected.xyzShape)}</span>
                {hasNonZeroOffset ? <span>at {formatOffset(parsedOffset)}</span> : null}
                <span>{inspected.tifCount} TIFFs</span>
                <span>{inspected.dtype}</span>
                {layer.kind === "segmentation" && layer.color?.trim() ? (
                  <span>color {layer.color.trim().toLowerCase()}</span>
                ) : null}
              </>
            ) : (
              <span>{layer.kind}</span>
            ),
          };
        }),
        // Once sources are valid, boxes are checked locally against the dataset extent so post-validation box edits stay accurate.
        ...boxes.map((box, index) => {
          const boxError = data.valid ? boxProblem(box, index, seenBoxNames, extent) : "invalid";
          const trimmedName = box.name.trim();
          if (trimmedName) seenBoxNames.add(trimmedName);
          const parsedSize = parseXyz(box.sizeXyz);
          const parsedOffset = parseXyz(box.offsetXyz);
          const validSize = Object.values(parsedSize).every(Number.isFinite);
          const validOffset = Object.values(parsedOffset).every(Number.isFinite);
          return {
            key: box.id,
            title: box.name,
            valid: data.valid ? boxError === null : data.boxes.some((item) => item.name === trimmedName),
            meta: (
              <>
                <span>box</span>
                <span>
                  XYZ{" "}
                  {validSize
                    ? formatShape(parsedSize)
                    : `${box.sizeXyz.x || "?"} x ${box.sizeXyz.y || "?"} x ${box.sizeXyz.z || "?"}`}
                </span>
                <span>
                  at{" "}
                  {validOffset
                    ? formatOffset(parsedOffset)
                    : `X, Y, Z ${box.offsetXyz.x || "?"}, ${box.offsetXyz.y || "?"}, ${box.offsetXyz.z || "?"}`}
                </span>
              </>
            ),
          };
        }),
      ]}
    />
  );
}

/** A segmentation layer's label color: typed as #RRGGBB or picked; empty for Neuroglancer's own colors. */
function LayerColorField({
  layerName,
  value,
  onChange,
}: {
  layerName: string;
  value: string;
  onChange: (next: string) => void;
}) {
  const valid = COLOR.test(value.trim());
  return (
    <div className={styles.colorControl}>
      <Field
        label="Color"
        className={styles.colorField}
        explanation="The color of every label of this layer in Neuroglancer, as #RRGGBB. Empty: Neuroglancer gives each label its own color."
      >
        <TextInput value={value} placeholder="none" onChange={(event) => onChange(event.target.value)} />
      </Field>
      <input
        type="color"
        className={styles.colorSwatch}
        aria-label={`Pick the color of ${layerName}`}
        value={valid ? value.trim().toLowerCase() : "#000000"}
        onChange={(event) => onChange(event.target.value)}
      />
    </div>
  );
}

function HashtagFilter({
  hashtags,
  selected,
  onToggle,
  onClear,
}: {
  hashtags: NeuroglancerLibraryHashtag[];
  selected: string[];
  onToggle: (tag: string) => void;
  onClear: () => void;
}) {
  const isSelected = (tag: string) => selected.some((item) => item.toLowerCase() === tag.toLowerCase());
  // A chosen hashtag stays listed after its last dataset loses it, so it can still be cleared.
  const missing = selected.filter((tag) => !hashtags.some((entry) => entry.tag.toLowerCase() === tag.toLowerCase()));
  const entries = [...hashtags, ...missing.map((tag) => ({ tag, count: 0, voxel: false }))];
  if (entries.length === 0) return null;
  return (
    <div className={styles.hashtagFilter} role="group" aria-label="Filter by hashtag">
      <Tooltip content="Show only datasets with every chosen hashtag.">
        <span className={styles.hashtagFilterLabel} tabIndex={0}>
          Hashtags
        </span>
      </Tooltip>
      {entries.map((entry) => (
        <Button
          key={entry.tag}
          size="compact"
          variant="secondary"
          aria-pressed={isSelected(entry.tag)}
          className={cx(styles.hashtagToggle, entry.voxel && styles.voxelToggle)}
          onClick={() => onToggle(entry.tag)}
        >
          {entry.tag}
          <span className={styles.hashtagCount} aria-label={`${entry.count} datasets`}>
            {entry.count}
          </span>
        </Button>
      ))}
      {selected.length > 0 ? (
        <Button size="compact" variant="quiet" onClick={onClear}>
          Clear
        </Button>
      ) : null}
    </div>
  );
}
