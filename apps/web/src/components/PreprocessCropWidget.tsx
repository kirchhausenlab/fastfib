import { useEffect, useMemo, useRef, useState } from "react";

import { Button, IconButton } from "../ui/Button";
import { cx } from "../lib/cx";
import styles from "./PreprocessCropWidget.module.css";
import { clampInt } from "../lib/format";

export type CropBounds = {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
};

export type U8GrayImage = {
  width: number;
  height: number;
  pixels: Uint8Array;
  source: "reduced" | "full-sampled" | "full-region";
  sourceBounds: CropBounds;
  z: number;
};

export type Bbox2d = CropBounds;

type DragHandle = "x0" | "x1" | "y0" | "y1";
type InteractionMode = "select" | "pan";
type DragState =
  | { kind: "handle"; handle: DragHandle; pointerId: number }
  | { kind: "select"; origin: { x: number; y: number }; pointerId: number }
  | {
      kind: "pan";
      pointerId: number;
      clientX: number;
      clientY: number;
      initialView: CropBounds;
    };

function clampView(view: CropBounds, fullWidth: number, fullHeight: number): CropBounds {
  const width = Math.min(fullWidth, Math.max(1, view.x1 - view.x0));
  const height = Math.min(fullHeight, Math.max(1, view.y1 - view.y0));
  const x0 = Math.min(fullWidth - width, Math.max(0, view.x0));
  const y0 = Math.min(fullHeight - height, Math.max(0, view.y0));
  return { x0, y0, x1: x0 + width, y1: y0 + height };
}

function pickHandle(
  point: { x: number; y: number },
  crop: CropBounds,
  tolerance: { x: number; y: number },
): DragHandle | null {
  const withinY = point.y >= crop.y0 - tolerance.y && point.y <= crop.y1 + tolerance.y;
  const withinX = point.x >= crop.x0 - tolerance.x && point.x <= crop.x1 + tolerance.x;
  if (withinY && Math.abs(point.x - crop.x0) <= tolerance.x) return "x0";
  if (withinY && Math.abs(point.x - crop.x1) <= tolerance.x) return "x1";
  if (withinX && Math.abs(point.y - crop.y0) <= tolerance.y) return "y0";
  if (withinX && Math.abs(point.y - crop.y1) <= tolerance.y) return "y1";
  return null;
}

function toSvgPoint(svg: SVGSVGElement, clientX: number, clientY: number): { x: number; y: number } {
  const pt = svg.createSVGPoint();
  pt.x = clientX;
  pt.y = clientY;
  const ctm = svg.getScreenCTM();
  if (!ctm) return { x: 0, y: 0 };
  const local = pt.matrixTransform(ctm.inverse());
  return { x: local.x, y: local.y };
}

function ViewerToolIcon({ name }: { name: "select" | "pan" | "zoom-in" | "zoom-out" | "fit-image" | "fit-roi" }) {
  if (name === "select") {
    return (
      <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
        <circle cx="12" cy="12" r="4.5" strokeDasharray="2.2 2.2" />
        <path d="M12 2.75v5M12 16.25v5M2.75 12h5M16.25 12h5" />
      </svg>
    );
  }

  if (name === "pan") {
    return (
      <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
        <path d="M7.5 12V7.5a1.5 1.5 0 0 1 3 0V11m0-1V5.5a1.5 1.5 0 0 1 3 0V10m0 0V6.5a1.5 1.5 0 0 1 3 0V11m0 0V8.5a1.5 1.5 0 0 1 3 0v6.75A5.75 5.75 0 0 1 13.75 21H12a5 5 0 0 1-4-2l-3.45-4.6a1.65 1.65 0 0 1 2.5-2.15L9 14" />
      </svg>
    );
  }

  if (name === "zoom-in" || name === "zoom-out") {
    return (
      <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
        <circle cx="10.5" cy="10.5" r="6.25" />
        <path d="m15 15 5.25 5.25M7.5 10.5h6" />
        {name === "zoom-in" ? <path d="M10.5 7.5v6" /> : null}
      </svg>
    );
  }

  if (name === "fit-image") {
    return (
      <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
        <path d="M9 4H4v5M15 4h5v5M20 15v5h-5M9 20H4v-5" />
        <path d="m7.5 16 3-3 2 2 2-2 2 3M9 9.25h.01" />
      </svg>
    );
  }

  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path d="M9 4H4v5M15 4h5v5M20 15v5h-5M9 20H4v-5" />
      <rect x="8" y="8" width="8" height="8" rx=".75" strokeDasharray="2 1.5" />
    </svg>
  );
}

export default function PreprocessCropWidget({
  fullWidth,
  fullHeight,
  minSize = 16,
  crop,
  view,
  preview,
  bboxOverlays,
  bboxIntersection,
  bboxUnion,
  bboxOutlinesVisible = true,
  onToggleBboxOutlines,
  onCropChange,
  onViewChange,
}: {
  fullWidth: number;
  fullHeight: number;
  minSize?: number;
  crop: CropBounds;
  view: CropBounds;
  preview: U8GrayImage | null;
  bboxOverlays?: Bbox2d[] | null;
  bboxIntersection?: Bbox2d | null;
  bboxUnion?: Bbox2d | null;
  bboxOutlinesVisible?: boolean;
  onToggleBboxOutlines?: () => void;
  onCropChange: (next: CropBounds) => void;
  onViewChange: (next: CropBounds) => void;
}) {
  const stageHostRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const dragRef = useRef<DragState | null>(null);

  const [hostWidth, setHostWidth] = useState(0);
  const [viewportHeight, setViewportHeight] = useState(() => window.innerHeight);
  const [hoverHandle, setHoverHandle] = useState<DragHandle | null>(null);
  const [mode, setMode] = useState<InteractionMode>("select");

  useEffect(() => {
    const host = stageHostRef.current;
    if (!host) return;
    const observer = new ResizeObserver((entries) => {
      const width = entries[0]?.contentRect.width ?? 0;
      setHostWidth(width);
    });
    observer.observe(host);
    const onResize = () => setViewportHeight(window.innerHeight);
    window.addEventListener("resize", onResize);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", onResize);
    };
  }, []);

  const stageSize = useMemo(() => {
    const viewWidth = Math.max(1, view.x1 - view.x0);
    const viewHeight = Math.max(1, view.y1 - view.y0);
    const maxWidth = Math.max(1, hostWidth);
    const maxHeight = Math.max(240, Math.min(640, viewportHeight * 0.65));
    const widthAtMaxHeight = maxHeight * (viewWidth / viewHeight);
    if (widthAtMaxHeight <= maxWidth) return { width: widthAtMaxHeight, height: maxHeight };
    return { width: maxWidth, height: maxWidth * (viewHeight / viewWidth) };
  }, [hostWidth, view.x0, view.x1, view.y0, view.y1, viewportHeight]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(stageSize.width * dpr));
    const height = Math.max(1, Math.round(stageSize.height * dpr));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
  }, [stageSize.height, stageSize.width]);

  useEffect(() => {
    if (!preview) {
      previewCanvasRef.current = null;
      return;
    }
    const previewCanvas = document.createElement("canvas");
    previewCanvas.width = preview.width;
    previewCanvas.height = preview.height;
    const context = previewCanvas.getContext("2d");
    if (!context) {
      previewCanvasRef.current = null;
      return;
    }
    const rgba = new Uint8ClampedArray(preview.width * preview.height * 4);
    for (let i = 0, j = 0; i < preview.pixels.length; i += 1, j += 4) {
      const value = preview.pixels[i] ?? 0;
      rgba[j] = value;
      rgba[j + 1] = value;
      rgba[j + 2] = value;
      rgba[j + 3] = 255;
    }
    context.putImageData(new ImageData(rgba, preview.width, preview.height), 0, 0);
    previewCanvasRef.current = previewCanvas;
  }, [preview]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const previewCanvas = previewCanvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.fillStyle = "#000";
    context.fillRect(0, 0, canvas.width, canvas.height);
    if (!preview || !previewCanvas) return;

    const source = preview.sourceBounds;
    const ix0 = Math.max(view.x0, source.x0);
    const iy0 = Math.max(view.y0, source.y0);
    const ix1 = Math.min(view.x1, source.x1);
    const iy1 = Math.min(view.y1, source.y1);
    if (ix1 <= ix0 || iy1 <= iy0) return;

    const sourceWidth = source.x1 - source.x0;
    const sourceHeight = source.y1 - source.y0;
    const viewWidth = view.x1 - view.x0;
    const viewHeight = view.y1 - view.y0;
    const sx = ((ix0 - source.x0) / sourceWidth) * preview.width;
    const sy = ((iy0 - source.y0) / sourceHeight) * preview.height;
    const sw = ((ix1 - ix0) / sourceWidth) * preview.width;
    const sh = ((iy1 - iy0) / sourceHeight) * preview.height;
    const dx = ((ix0 - view.x0) / viewWidth) * canvas.width;
    const dy = ((iy0 - view.y0) / viewHeight) * canvas.height;
    const dw = ((ix1 - ix0) / viewWidth) * canvas.width;
    const dh = ((iy1 - iy0) / viewHeight) * canvas.height;
    context.imageSmoothingEnabled = true;
    context.drawImage(previewCanvas, sx, sy, sw, sh, dx, dy, dw, dh);
  }, [preview, stageSize.height, stageSize.width, view.x0, view.x1, view.y0, view.y1]);

  const computeTolerance = (): { x: number; y: number } => {
    const svg = svgRef.current;
    if (!svg) return { x: 12, y: 12 };
    const rect = svg.getBoundingClientRect();
    return {
      x: rect.width > 0 ? ((view.x1 - view.x0) / rect.width) * 10 : 10,
      y: rect.height > 0 ? ((view.y1 - view.y0) / rect.height) * 10 : 10,
    };
  };

  const applyHandleDrag = (handle: DragHandle, raw: { x: number; y: number }) => {
    const next = { ...crop };
    if (handle === "x0") next.x0 = clampInt(raw.x, 0, crop.x1 - minSize);
    if (handle === "x1") next.x1 = clampInt(raw.x, crop.x0 + minSize, fullWidth);
    if (handle === "y0") next.y0 = clampInt(raw.y, 0, crop.y1 - minSize);
    if (handle === "y1") next.y1 = clampInt(raw.y, crop.y0 + minSize, fullHeight);
    onCropChange(next);
  };

  const zoomAt = (factor: number, anchor?: { x: number; y: number }) => {
    const width = view.x1 - view.x0;
    const height = view.y1 - view.y0;
    const nextWidth = Math.min(fullWidth, Math.max(64, width * factor));
    const nextHeight = Math.min(fullHeight, Math.max(64, height * factor));
    const focus = anchor ?? { x: (view.x0 + view.x1) / 2, y: (view.y0 + view.y1) / 2 };
    const rx = width > 0 ? (focus.x - view.x0) / width : 0.5;
    const ry = height > 0 ? (focus.y - view.y0) / height : 0.5;
    onViewChange(
      clampView(
        {
          x0: focus.x - rx * nextWidth,
          x1: focus.x + (1 - rx) * nextWidth,
          y0: focus.y - ry * nextHeight,
          y1: focus.y + (1 - ry) * nextHeight,
        },
        fullWidth,
        fullHeight,
      ),
    );
  };

  const zoomAtRef = useRef(zoomAt);
  zoomAtRef.current = zoomAt;

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const anchor = toSvgPoint(svg, event.clientX, event.clientY);
      zoomAtRef.current(Math.exp(event.deltaY * 0.0015), anchor);
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  }, []);

  const handleCursor =
    hoverHandle === "x0" || hoverHandle === "x1"
      ? "ew-resize"
      : hoverHandle === "y0" || hoverHandle === "y1"
        ? "ns-resize"
        : "crosshair";
  const cursor = mode === "pan" ? (dragRef.current ? "grabbing" : "grab") : handleCursor;
  const previewLabel =
    preview?.source === "reduced"
      ? "Reduced-page overview"
      : preview?.source === "full-region"
        ? "Full-resolution region"
        : "Sampled full-resolution overview";
  const hasBboxAnalysis = bboxOverlays != null;

  return (
    <div className={styles.viewer}>
      <div className={styles.grid}>
        <div className={styles.toolbar} aria-label="Crop viewer controls">
          <IconButton
            label="Select ROI"
            title="Draw a new ROI or drag its edges to resize it."
            variant="secondary"
            className={cx(styles.toolButton, mode === "select" && styles.toolActive)}
            aria-pressed={mode === "select"}
            onClick={() => setMode("select")}
          >
            <ViewerToolIcon name="select" />
          </IconButton>
          <IconButton
            label="Pan"
            title="Drag the preview to move around the image."
            variant="secondary"
            className={cx(styles.toolButton, mode === "pan" && styles.toolActive)}
            aria-pressed={mode === "pan"}
            onClick={() => setMode("pan")}
          >
            <ViewerToolIcon name="pan" />
          </IconButton>
          <IconButton
            label="Zoom in"
            title="Magnify the preview around its center."
            variant="secondary"
            className={styles.toolButton}
            onClick={() => zoomAt(1 / 1.6)}
          >
            <ViewerToolIcon name="zoom-in" />
          </IconButton>
          <IconButton
            label="Zoom out"
            title="Show more of the image around the preview center."
            variant="secondary"
            className={styles.toolButton}
            onClick={() => zoomAt(1.6)}
          >
            <ViewerToolIcon name="zoom-out" />
          </IconButton>
          <IconButton
            label="Fit image"
            title="Fit the full plane inside the preview."
            variant="secondary"
            className={styles.toolButton}
            onClick={() => onViewChange({ x0: 0, y0: 0, x1: fullWidth, y1: fullHeight })}
          >
            <ViewerToolIcon name="fit-image" />
          </IconButton>
          <IconButton
            label="Fit ROI"
            title="Zoom the preview to the selected ROI."
            variant="secondary"
            className={styles.toolButton}
            onClick={() => {
              const padX = Math.max(32, (crop.x1 - crop.x0) * 0.1);
              const padY = Math.max(32, (crop.y1 - crop.y0) * 0.1);
              onViewChange(
                clampView(
                  { x0: crop.x0 - padX, y0: crop.y0 - padY, x1: crop.x1 + padX, y1: crop.y1 + padY },
                  fullWidth,
                  fullHeight,
                ),
              );
            }}
          >
            <ViewerToolIcon name="fit-roi" />
          </IconButton>
        </div>

        <div className={styles.stageColumn}>
          <div ref={stageHostRef} className={styles.stageHost}>
            <div className={styles.stage} style={{ width: stageSize.width, height: stageSize.height, cursor }}>
              <canvas ref={canvasRef} className={styles.canvas} />
              <svg
                ref={svgRef}
                className={styles.overlay}
                viewBox={`${view.x0} ${view.y0} ${view.x1 - view.x0} ${view.y1 - view.y0}`}
                preserveAspectRatio="none"
                role="img"
                aria-label="Crop selection"
                onPointerMove={(event) => {
                  const svg = svgRef.current;
                  if (!svg) return;
                  const drag = dragRef.current;
                  const point = toSvgPoint(svg, event.clientX, event.clientY);
                  if (!drag) {
                    setHoverHandle(mode === "select" ? pickHandle(point, crop, computeTolerance()) : null);
                    return;
                  }
                  if (drag.kind === "handle") {
                    applyHandleDrag(drag.handle, point);
                  } else if (drag.kind === "select") {
                    const x0 = clampInt(Math.min(drag.origin.x, point.x), 0, fullWidth - minSize);
                    const y0 = clampInt(Math.min(drag.origin.y, point.y), 0, fullHeight - minSize);
                    const x1 = clampInt(Math.max(drag.origin.x, point.x), x0 + minSize, fullWidth);
                    const y1 = clampInt(Math.max(drag.origin.y, point.y), y0 + minSize, fullHeight);
                    onCropChange({ x0, y0, x1, y1 });
                  } else {
                    const rect = svg.getBoundingClientRect();
                    const dx =
                      rect.width > 0
                        ? ((event.clientX - drag.clientX) / rect.width) * (drag.initialView.x1 - drag.initialView.x0)
                        : 0;
                    const dy =
                      rect.height > 0
                        ? ((event.clientY - drag.clientY) / rect.height) * (drag.initialView.y1 - drag.initialView.y0)
                        : 0;
                    onViewChange(
                      clampView(
                        {
                          x0: drag.initialView.x0 - dx,
                          x1: drag.initialView.x1 - dx,
                          y0: drag.initialView.y0 - dy,
                          y1: drag.initialView.y1 - dy,
                        },
                        fullWidth,
                        fullHeight,
                      ),
                    );
                  }
                }}
                onPointerLeave={() => setHoverHandle(null)}
                onPointerDown={(event) => {
                  const svg = svgRef.current;
                  if (!svg || event.button !== 0) return;
                  const point = toSvgPoint(svg, event.clientX, event.clientY);
                  if (mode === "pan") {
                    dragRef.current = {
                      kind: "pan",
                      pointerId: event.pointerId,
                      clientX: event.clientX,
                      clientY: event.clientY,
                      initialView: view,
                    };
                  } else {
                    const handle = pickHandle(point, crop, computeTolerance());
                    dragRef.current = handle
                      ? { kind: "handle", handle, pointerId: event.pointerId }
                      : { kind: "select", origin: point, pointerId: event.pointerId };
                  }
                  svg.setPointerCapture(event.pointerId);
                }}
                onPointerUp={(event) => {
                  const svg = svgRef.current;
                  const drag = dragRef.current;
                  if (!svg || !drag || drag.pointerId !== event.pointerId) return;
                  dragRef.current = null;
                  svg.releasePointerCapture(event.pointerId);
                }}
                onPointerCancel={(event) => {
                  const svg = svgRef.current;
                  const drag = dragRef.current;
                  if (!svg || !drag || drag.pointerId !== event.pointerId) return;
                  dragRef.current = null;
                  svg.releasePointerCapture(event.pointerId);
                }}
              >
                <rect
                  x={0}
                  y={0}
                  width={fullWidth}
                  height={fullHeight}
                  fill="none"
                  stroke="rgba(255,255,255,0.7)"
                  vectorEffect="non-scaling-stroke"
                />
                <rect
                  x={crop.x0}
                  y={crop.y0}
                  width={Math.max(0, crop.x1 - crop.x0)}
                  height={Math.max(0, crop.y1 - crop.y0)}
                  fill="rgba(56, 189, 248, 0.18)"
                />

                {bboxOutlinesVisible ? (
                  <>
                    {bboxOverlays?.map((bbox) => (
                      <rect
                        key={`${bbox.x0},${bbox.y0},${bbox.x1},${bbox.y1}`}
                        x={bbox.x0}
                        y={bbox.y0}
                        width={Math.max(0, bbox.x1 - bbox.x0)}
                        height={Math.max(0, bbox.y1 - bbox.y0)}
                        fill="none"
                        stroke="var(--bbox-per-plane)"
                        strokeOpacity={0.95}
                        strokeDasharray="6 4"
                        vectorEffect="non-scaling-stroke"
                      />
                    ))}
                    {bboxIntersection ? (
                      <rect
                        x={bboxIntersection.x0}
                        y={bboxIntersection.y0}
                        width={bboxIntersection.x1 - bboxIntersection.x0}
                        height={bboxIntersection.y1 - bboxIntersection.y0}
                        fill="none"
                        stroke="var(--bbox-intersection)"
                        strokeOpacity={0.95}
                        strokeDasharray="6 4"
                        strokeWidth={2}
                        vectorEffect="non-scaling-stroke"
                      />
                    ) : null}
                    {bboxUnion ? (
                      <rect
                        x={bboxUnion.x0}
                        y={bboxUnion.y0}
                        width={bboxUnion.x1 - bboxUnion.x0}
                        height={bboxUnion.y1 - bboxUnion.y0}
                        fill="none"
                        stroke="var(--bbox-union)"
                        strokeOpacity={0.95}
                        strokeDasharray="6 4"
                        strokeWidth={2}
                        vectorEffect="non-scaling-stroke"
                      />
                    ) : null}
                  </>
                ) : null}

                <line
                  x1={crop.x0}
                  x2={crop.x0}
                  y1={0}
                  y2={fullHeight}
                  stroke="rgba(56, 189, 248, 0.9)"
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                />
                <line
                  x1={crop.x1}
                  x2={crop.x1}
                  y1={0}
                  y2={fullHeight}
                  stroke="rgba(56, 189, 248, 0.9)"
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                />
                <line
                  x1={0}
                  x2={fullWidth}
                  y1={crop.y0}
                  y2={crop.y0}
                  stroke="rgba(56, 189, 248, 0.9)"
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                />
                <line
                  x1={0}
                  x2={fullWidth}
                  y1={crop.y1}
                  y2={crop.y1}
                  stroke="rgba(56, 189, 248, 0.9)"
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                />
                <rect
                  x={crop.x0}
                  y={crop.y0}
                  width={Math.max(0, crop.x1 - crop.x0)}
                  height={Math.max(0, crop.y1 - crop.y0)}
                  fill="none"
                  stroke="rgba(56, 189, 248, 0.95)"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
            </div>
          </div>
          <span className={styles.previewSource}>{previewLabel}</span>
        </div>

        <aside
          className={cx(styles.legend, !hasBboxAnalysis && styles.legendEmpty)}
          aria-label="Bounding box overlay controls"
          aria-hidden={!hasBboxAnalysis}
        >
          {hasBboxAnalysis ? (
            <>
              <Button
                variant="secondary"
                size="compact"
                className={styles.legendToggle}
                disabled={!onToggleBboxOutlines}
                aria-pressed={bboxOutlinesVisible}
                title="Show or hide the detected specimen bounds on the preview."
                onClick={onToggleBboxOutlines}
              >
                {bboxOutlinesVisible ? "Hide bbox outlines" : "Show bbox outlines"}
              </Button>
              <div className={styles.legendItems} aria-label="Bounding box overlay legend">
                <span className={styles.legendItem}>
                  <span className={cx(styles.swatch, styles.perPlane)} aria-hidden="true" /> Per-plane bboxes
                </span>
                {bboxUnion ? (
                  <span className={styles.legendItem}>
                    <span className={cx(styles.swatch, styles.union)} aria-hidden="true" /> Union bbox
                  </span>
                ) : null}
                {bboxIntersection ? (
                  <span className={styles.legendItem}>
                    <span className={cx(styles.swatch, styles.intersection)} aria-hidden="true" /> Intersection bbox
                  </span>
                ) : (
                  <span className={cx(styles.legendItem, styles.legendMuted)}>No common intersection bbox</span>
                )}
              </div>
            </>
          ) : null}
        </aside>
      </div>
    </div>
  );
}
