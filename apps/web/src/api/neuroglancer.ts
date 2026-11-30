import { request, requestJson } from "./http";

export type NeuroglancerLayerKind = "image" | "segmentation";

export type VoxelSizeNm = { x: number; y: number; z: number };

export type NeuroglancerConfig = {
  libraryRoot: string;
  /** The conversion settings the form starts from. */
  defaults: {
    chunk_shape_zyx: [number, number, number];
    shard_shape_zyx: [number, number, number];
    compressor: string;
    compressor_level: number;
    verify_samples: number;
  };
};

/** Voxels from the dataset's origin to a layer's first voxel. */
export type VoxelOffset = { x: number; y: number; z: number };

export type NeuroglancerLayerInput = {
  name: string;
  kind: NeuroglancerLayerKind;
  sourceDir: string;
  /** The first layer sits at 0 and sets the dataset's extent; every other layer must fit inside it. */
  offsetXyz: VoxelOffset;
  /** Segmentation layers only: the color of every label in the viewer, "#RRGGBB"; empty for none. */
  color?: string;
};

/** A labelled box with no data, such as where a crop was cut; offset and size in voxels. */
export type NeuroglancerBoxInput = {
  name: string;
  offsetXyz: VoxelOffset;
  sizeXyz: { x: number; y: number; z: number };
};

export type NeuroglancerConversionPayload = {
  datasetName: string;
  outputSlug: string;
  voxelSizeNmXyz: VoxelSizeNm;
  layers: NeuroglancerLayerInput[];
  boxes?: NeuroglancerBoxInput[];
  libraryRoot?: string;
  overwrite: boolean;
  chunkShapeZyx?: [number, number, number];
  shardShapeZyx?: [number, number, number];
  compressor?: string;
  compressorLevel?: number;
  verifySamples?: number;
  validationId?: string;
  /** Library metadata; on overwrite, an empty value keeps the dataset's existing one. */
  description?: string;
  hashtags?: string[];
  /** Also copy each layer's source TIFFs into <save name>_tiff/<layer>/; off: no TIFF folder. */
  includeTiffs?: boolean;
};

type NeuroglancerValidationLayer = {
  name: string;
  kind: NeuroglancerLayerKind;
  sourceDir: string;
  tifCount: number;
  dtype: string;
  xyzShape: [number, number, number];
  xyzOffset: [number, number, number];
  /** Lowercase "#rrggbb", or null when the layer has none. */
  color: string | null;
};

type NeuroglancerValidationBox = {
  name: string;
  xyzOffset: [number, number, number];
  xyzShape: [number, number, number];
};

export type NeuroglancerConflict = { outputDir: string; slug: string };

export type NeuroglancerValidationResponse = {
  valid: boolean;
  reasons: string[];
  conflicts: NeuroglancerConflict[];
  outputDir: string;
  xyzShape: [number, number, number] | null;
  layers: NeuroglancerValidationLayer[];
  boxes: NeuroglancerValidationBox[];
  libraryRoot: string;
  settings: Record<string, unknown>;
  validationId: string | null;
};

type NeuroglancerManifestLayer = {
  id: string;
  name: string;
  kind: NeuroglancerLayerKind;
  relative_path: string;
  dtype: string;
  shape_xyz: { x: number; y: number; z: number };
  /** Absent in datasets converted before layers could be placed; read it as 0, 0, 0. */
  offset_xyz?: VoxelOffset;
  multiscale_levels: number;
  /** Segmentation layers may have `color`, "#rrggbb", the color of every label in the viewer. */
  rendering?: { color?: string } & Record<string, unknown>;
};

/** A labelled box with no data, in voxels of the dataset grid. */
type NeuroglancerManifestBox = {
  id: string;
  name: string;
  offset_xyz: VoxelOffset;
  shape_xyz: { x: number; y: number; z: number };
};

export type NeuroglancerManifest = {
  schema_version: number;
  dataset_id: string;
  slug: string;
  display_name: string;
  created_at: string;
  updated_at: string;
  status: "converting" | "ready" | "failed" | string;
  /** Why the conversion failed; only on failed datasets, which the library does not list. */
  error?: string;
  voxel_size_nm_xyz: VoxelSizeNm;
  shape_xyz: { x: number; y: number; z: number };
  layers: NeuroglancerManifestLayer[];
  /** Absent when the dataset has no boxes. */
  boxes?: NeuroglancerManifestBox[];
  conversion: Record<string, unknown>;
  cover_images: Array<{ layer_id: string; relative_path: string }>;
  hashtags: string[];
  /** Read-only hashtag of the voxel size, such as "#1x1x1nm" or "#5x5x10nm"; derived by the server. */
  voxel_hashtag: string | null;
  description: string;
};

/** A hashtag in use in the library, with the number of datasets carrying it. */
export type NeuroglancerLibraryHashtag = { tag: string; count: number; voxel: boolean };

/** A library folder whose manifest cannot be read or has another schema version. */
export type NeuroglancerUnreadableDataset = {
  datasetId: string;
  path: string;
  error: string;
};

type NeuroglancerDatasetsResponse = {
  libraryRoot: string;
  datasets: NeuroglancerManifest[];
  /** Every hashtag of the library, whatever the filter. */
  hashtags: NeuroglancerLibraryHashtag[];
  unreadable: NeuroglancerUnreadableDataset[];
};

type NeuroglancerOpenResponse = {
  url: string;
  state: Record<string, unknown>;
};

function encodeLibraryRootToken(libraryRoot: string): string {
  const bytes = new TextEncoder().encode(libraryRoot);
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function toServerPayload(payload: NeuroglancerConversionPayload) {
  return {
    dataset_name: payload.datasetName,
    output_slug: payload.outputSlug,
    voxel_size_nm_xyz: payload.voxelSizeNmXyz,
    layers: payload.layers.map((layer) => ({
      name: layer.name,
      kind: layer.kind,
      source_dir: layer.sourceDir,
      offset_xyz: layer.offsetXyz,
      color: layer.kind === "segmentation" && layer.color?.trim() ? layer.color.trim() : null,
    })),
    boxes: (payload.boxes ?? []).map((box) => ({
      name: box.name,
      offset_xyz: box.offsetXyz,
      size_xyz: box.sizeXyz,
    })),
    library_root: payload.libraryRoot ?? undefined,
    overwrite: payload.overwrite,
    chunk_shape_zyx: payload.chunkShapeZyx ?? undefined,
    shard_shape_zyx: payload.shardShapeZyx ?? undefined,
    compressor: payload.compressor ?? undefined,
    compressor_level: payload.compressorLevel ?? undefined,
    verify_samples: payload.verifySamples ?? undefined,
    validation_id: payload.validationId ?? undefined,
    description: payload.description ?? "",
    hashtags: payload.hashtags ?? [],
    include_tiffs: payload.includeTiffs ?? false,
  };
}

export async function fetchNeuroglancerConfig(options?: { signal?: AbortSignal }): Promise<NeuroglancerConfig> {
  return requestJson<NeuroglancerConfig>("/api/neuroglancer/config", "Neuroglancer config failed", {
    signal: options?.signal,
  });
}

export async function validateNeuroglancerConversion(
  payload: NeuroglancerConversionPayload,
  options?: { signal?: AbortSignal },
): Promise<NeuroglancerValidationResponse> {
  return requestJson<NeuroglancerValidationResponse>("/api/neuroglancer/validate", "Neuroglancer validation failed", {
    body: toServerPayload(payload),
    signal: options?.signal,
  });
}

/** Queue a conversion; a ConflictsError<NeuroglancerConflict> asks to confirm replacing the dataset. */
export async function startNeuroglancerConversion(payload: NeuroglancerConversionPayload): Promise<void> {
  await request("/api/neuroglancer/convert/start?queue=true", "Start Neuroglancer conversion failed", {
    conflicts: true,
    body: toServerPayload(payload),
  });
}

export async function fetchNeuroglancerDatasets(options?: {
  signal?: AbortSignal;
  filter?: string;
  /** Only datasets carrying all of these hashtags (case-insensitive). */
  hashtags?: string[];
  sort?: "created" | "updated" | "name" | "status";
  order?: "asc" | "desc";
  libraryRoot?: string;
}): Promise<NeuroglancerDatasetsResponse> {
  const params = new URLSearchParams();
  params.set("sort", options?.sort ?? "name");
  params.set("order", options?.order ?? "asc");
  if (options?.filter) params.set("filter", options.filter);
  for (const tag of options?.hashtags ?? []) params.append("hashtag", tag);
  if (options?.libraryRoot) params.set("library_root", options.libraryRoot);
  return requestJson<NeuroglancerDatasetsResponse>(
    `/api/neuroglancer/datasets?${params.toString()}`,
    "List Neuroglancer datasets failed",
    { signal: options?.signal },
  );
}

function libraryRootQuery(libraryRoot: string | undefined): string {
  return libraryRoot ? `?${new URLSearchParams({ library_root: libraryRoot }).toString()}` : "";
}

export async function updateNeuroglancerDatasetHashtags(payload: {
  datasetId: string;
  hashtags: string[];
  libraryRoot?: string;
}): Promise<NeuroglancerManifest> {
  return requestJson<NeuroglancerManifest>(
    `/api/neuroglancer/datasets/${encodeURIComponent(payload.datasetId)}/hashtags${libraryRootQuery(payload.libraryRoot)}`,
    "Update Neuroglancer hashtags failed",
    { method: "PATCH", body: { hashtags: payload.hashtags } },
  );
}

export async function updateNeuroglancerDatasetDescription(payload: {
  datasetId: string;
  description: string;
  libraryRoot?: string;
}): Promise<NeuroglancerManifest> {
  return requestJson<NeuroglancerManifest>(
    `/api/neuroglancer/datasets/${encodeURIComponent(payload.datasetId)}/description${libraryRootQuery(payload.libraryRoot)}`,
    "Update Neuroglancer description failed",
    { method: "PATCH", body: { description: payload.description } },
  );
}

export async function openNeuroglancerDataset(payload: {
  datasetId: string;
  layerIds?: string[];
  libraryRoot?: string;
  includeSegmentationVolume?: boolean;
  publicBaseUrl?: string;
}): Promise<NeuroglancerOpenResponse> {
  return requestJson<NeuroglancerOpenResponse>("/api/neuroglancer/open", "Open Neuroglancer failed", {
    body: {
      dataset_id: payload.datasetId,
      layer_ids: payload.layerIds ?? null,
      library_root: payload.libraryRoot ?? null,
      include_segmentation_volume: payload.includeSegmentationVolume ?? false,
      public_base_url: payload.publicBaseUrl ?? null,
    },
  });
}

export function neuroglancerDataUrl(datasetId: string, relativePath: string, libraryRoot?: string): string {
  const encodedRelativePath = relativePath
    .split("/")
    .map((part) => encodeURIComponent(part))
    .join("/");
  if (libraryRoot) {
    return `/api/neuroglancer/data-root/${encodeLibraryRootToken(libraryRoot)}/${encodeURIComponent(datasetId)}/${encodedRelativePath}`;
  }
  return `/api/neuroglancer/data/${encodeURIComponent(datasetId)}/${encodedRelativePath}`;
}
