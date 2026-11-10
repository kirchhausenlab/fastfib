import { request, requestJson } from "./http";

export type DatasetValidationItem = {
  path: string;
  resolvedPath: string | null;
  valid: boolean;
  reasons: string[];
  tifCount: number | null;
  shape2d: [number, number] | null;
  /** Pixel dtype shared by every TIFF of the folder, e.g. "uint8"; null when unreadable. */
  dtype: string | null;
  firstPixelValue?: number | null;
  preprocessCapabilities: {
    reducedPage: {
      status: "available" | "absent" | "inconsistent";
      pageIndex: number | null;
      shape2d: [number, number] | null;
    };
    fibicsBbox: {
      available: boolean;
      cval: number | null;
      runs: BboxRun[] | null;
    };
  };
};

export type ValidateDatasetsResponse = {
  valid: boolean;
  reasons: string[];
  tifCountExpected: number | null;
  xyzShapeExpected?: [number, number, number] | null;
  datasets: DatasetValidationItem[];
  fsRoots?: string[];
  fsRootsInvalid?: string[];
};

export async function validateDatasets(
  paths: string[],
  options?: { roundDownShapes?: boolean; signal?: AbortSignal },
): Promise<ValidateDatasetsResponse> {
  const body: { paths: string[]; round_down_shapes?: true } = { paths };
  if (options?.roundDownShapes) body.round_down_shapes = true;
  return requestJson<ValidateDatasetsResponse>("/api/preprocess/validate-datasets", "Validate datasets failed", {
    body,
    signal: options?.signal,
  });
}

type PrimaryPreviewResponse = {
  width: number;
  height: number;
  pixels: Uint8Array;
  source: "reduced" | "full-sampled" | "full-region";
  sourceBounds: { x0: number; y0: number; x1: number; y1: number };
  z: number;
};

type BboxRun = {
  kind: "bbox" | "empty";
  z0: number;
  z1: number;
  x0: number | null;
  y0: number | null;
  x1: number | null;
  y1: number | null;
};

export type BboxAnalysisStatusResponse = {
  jobId: string;
  dir: string;
  /** The mask value as the server writes it: a number as text, "NaN" or "none". */
  cval: string;
  roundDownShapes?: boolean;
  canonicalShape2d?: [number, number] | null;
  /** What the boxes were read from. "metadata" is never sent by the server: the page sets it when it
   * takes the boxes from the Fibics tags that validation already read, without an analysis job. */
  source: "detecting" | "metadata" | "reduced" | "full";
  approximate: boolean;
  reducedShape2d?: [number, number] | null;
  safetyMarginReducedPx?: number | null;
  workersUsed?: number | null;
  status: "running" | "completed" | "failed" | "halted";
  processed: number;
  total: number;
  createdAtMs: number;
  finishedAtMs: number | null;
  /** The server's clock when it answered; elapsed time is measured against it. */
  nowMs: number;
  error: string | null;
  runs: BboxRun[] | null;
};

/** The input mask value: a number, "NaN" (float data), or null for "No mask". */
export type MaskCval = number | "NaN" | null;

function maskCvalParam(cval: MaskCval | undefined): string {
  return cval === null ? "none" : String(cval ?? 0);
}

export async function fetchPrimaryPreview(
  dir: string,
  options?: {
    cval?: MaskCval;
    maxDim?: number;
    z?: number;
    region?: { x0: number; y0: number; x1: number; y1: number };
    signal?: AbortSignal;
  },
): Promise<PrimaryPreviewResponse> {
  const params = new URLSearchParams();
  params.set("dir", dir);
  params.set("cval", maskCvalParam(options?.cval));
  params.set("max_dim", String(options?.maxDim ?? 640));
  params.set("z", String(options?.z ?? 0));
  if (options?.region) {
    params.set("x0", String(options.region.x0));
    params.set("y0", String(options.region.y0));
    params.set("x1", String(options.region.x1));
    params.set("y1", String(options.region.y1));
  }

  const resp = await request(`/api/preprocess/preview-primary?${params.toString()}`, "Preview failed", {
    accept: "application/octet-stream",
    signal: options?.signal,
  });

  const widthText = resp.headers.get("X-FastFIB-Width");
  const heightText = resp.headers.get("X-FastFIB-Height");
  const width = widthText ? Number.parseInt(widthText, 10) : NaN;
  const height = heightText ? Number.parseInt(heightText, 10) : NaN;
  const source = resp.headers.get("X-FastFIB-Source");
  const sourceX0 = Number.parseInt(resp.headers.get("X-FastFIB-Source-X0") ?? "", 10);
  const sourceY0 = Number.parseInt(resp.headers.get("X-FastFIB-Source-Y0") ?? "", 10);
  const sourceX1 = Number.parseInt(resp.headers.get("X-FastFIB-Source-X1") ?? "", 10);
  const sourceY1 = Number.parseInt(resp.headers.get("X-FastFIB-Source-Y1") ?? "", 10);
  const z = Number.parseInt(resp.headers.get("X-FastFIB-Z") ?? "", 10);

  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    throw new Error("Preview failed: missing size headers.");
  }
  if (source !== "reduced" && source !== "full-sampled" && source !== "full-region") {
    throw new Error("Preview failed: missing source header.");
  }
  if (![sourceX0, sourceY0, sourceX1, sourceY1, z].every(Number.isFinite)) {
    throw new Error("Preview failed: missing source-coordinate headers.");
  }

  const buffer = await resp.arrayBuffer();
  const pixels = new Uint8Array(buffer);
  if (pixels.length !== width * height) {
    throw new Error(`Preview failed: unexpected payload size (${pixels.length} bytes).`);
  }

  return {
    width,
    height,
    pixels,
    source,
    sourceBounds: { x0: sourceX0, y0: sourceY0, x1: sourceX1, y1: sourceY1 },
    z,
  };
}

export async function startBboxAnalysis(
  dir: string,
  options?: { cval?: MaskCval; workers?: number; roundDownShapes?: boolean; signal?: AbortSignal },
): Promise<{ jobId: string; total: number }> {
  const json = await requestJson<unknown>("/api/preprocess/bbox-analysis/start", "Start bbox analysis failed", {
    body: {
      dir,
      cval: options?.cval === undefined ? 0 : options.cval,
      workers: options?.workers ?? null,
      round_down_shapes: options?.roundDownShapes ?? false,
    },
    signal: options?.signal,
  });
  const { jobId, total } = (json ?? {}) as { jobId?: unknown; total?: unknown };
  if (typeof jobId !== "string" || typeof total !== "number") {
    throw new Error("Start bbox analysis failed: invalid response.");
  }
  return { jobId, total };
}

export async function fetchBboxAnalysisStatus(
  jobId: string,
  options?: { signal?: AbortSignal },
): Promise<BboxAnalysisStatusResponse> {
  const params = new URLSearchParams();
  params.set("job_id", jobId);
  return requestJson<BboxAnalysisStatusResponse>(
    `/api/preprocess/bbox-analysis/status?${params.toString()}`,
    "BBox analysis status failed",
    { signal: options?.signal },
  );
}

export async function cancelBboxAnalysis(jobId: string): Promise<void> {
  await request("/api/preprocess/bbox-analysis/cancel", "Cancel bbox analysis failed", { body: { job_id: jobId } });
}
