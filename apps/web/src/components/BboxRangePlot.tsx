import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { useEffect, useMemo, useRef, useState } from "react";

import styles from "./BboxRangePlot.module.css";

type RangeSeries = {
  label: string;
  color: string;
  dataMin: Float64Array;
  dataMax: Float64Array;
  minLabel?: string;
  maxLabel?: string;
  spanLabel?: string;
};

type CursorValue = {
  z: number;
  min: number | null;
  max: number | null;
};

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function cssVar(name: string, fallback: string): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value.length > 0 ? value : fallback;
}

function vlinePlugin(zValues: number[], color: string) {
  return {
    hooks: {
      draw: [
        (u: uPlot) => {
          if (zValues.length === 0) return;
          const ctx = u.ctx;
          const { left, top, height, width } = u.bbox;
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.75;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          for (const z of zValues) {
            const px = u.valToPos(z, "x", true);
            if (px < left || px > left + width) continue;
            ctx.moveTo(px, top);
            ctx.lineTo(px, top + height);
          }
          ctx.stroke();
          ctx.restore();
        },
      ],
    },
  } satisfies uPlot.Plugin;
}

function bandFillPlugin(seriesMinIdx: number, seriesMaxIdx: number, color: string) {
  return {
    hooks: {
      draw: [
        (u: uPlot) => {
          const min = u.data[seriesMinIdx] as ArrayLike<number>;
          const max = u.data[seriesMaxIdx] as ArrayLike<number>;
          const x = u.data[0] as ArrayLike<number>;
          const ctx = u.ctx;

          ctx.save();
          ctx.fillStyle = color;
          ctx.beginPath();

          let segmentStart = -1;
          for (let i = 0; i < x.length; i += 1) {
            const lo = min[i];
            const hi = max[i];
            const valid = Number.isFinite(lo) && Number.isFinite(hi);
            if (valid && segmentStart === -1) segmentStart = i;
            if ((!valid || i === x.length - 1) && segmentStart !== -1) {
              const end = valid && i === x.length - 1 ? i : i - 1;

              ctx.beginPath();
              for (let j = segmentStart; j <= end; j += 1) {
                const px = u.valToPos(x[j] as number, "x", true);
                const py = u.valToPos(max[j] as number, "y", true);
                if (j === segmentStart) ctx.moveTo(px, py);
                else ctx.lineTo(px, py);
              }
              for (let j = end; j >= segmentStart; j -= 1) {
                const px = u.valToPos(x[j] as number, "x", true);
                const py = u.valToPos(min[j] as number, "y", true);
                ctx.lineTo(px, py);
              }
              ctx.closePath();
              ctx.fill();

              segmentStart = -1;
            }
          }

          ctx.restore();
        },
      ],
    },
  } satisfies uPlot.Plugin;
}

function zoomPlugin({ minZ, maxZ, reset }: { minZ: number; maxZ: number; reset: () => void }) {
  let onDblClick: ((event: MouseEvent) => void) | null = null;
  let onWheel: ((event: WheelEvent) => void) | null = null;
  return {
    hooks: {
      ready: [
        (u: uPlot) => {
          const over = u.over;
          onDblClick = (event: MouseEvent) => {
            event.preventDefault();
            reset();
          };
          over.addEventListener("dblclick", onDblClick);

          onWheel = (event: WheelEvent) => {
            event.preventDefault();
            const { left } = u.cursor;
            if (!isFiniteNumber(left)) return;
            const xVal = u.posToVal(left, "x");
            if (!Number.isFinite(xVal)) return;

            const { min, max } = u.scales.x;
            const curMin = min ?? minZ;
            const curMax = max ?? maxZ;
            const span = curMax - curMin;
            if (!(span > 0)) return;

            const zoomIn = event.deltaY < 0;
            const factor = zoomIn ? 0.85 : 1.15;
            const nextSpan = Math.max(10, Math.min(maxZ - minZ, span * factor));
            const t = (xVal - curMin) / span;
            let nextMin = xVal - t * nextSpan;
            let nextMax = nextMin + nextSpan;

            if (nextMin < minZ) {
              nextMin = minZ;
              nextMax = nextMin + nextSpan;
            }
            if (nextMax > maxZ) {
              nextMax = maxZ;
              nextMin = nextMax - nextSpan;
            }

            u.setScale("x", { min: nextMin, max: nextMax });
          };

          over.addEventListener("wheel", onWheel, { passive: false });
        },
      ],
      destroy: [
        (u: uPlot) => {
          const over = u.over;
          if (onDblClick) over.removeEventListener("dblclick", onDblClick);
          if (onWheel) over.removeEventListener("wheel", onWheel);
          onDblClick = null;
          onWheel = null;
        },
      ],
      setSelect: [
        (u: uPlot) => {
          const { left, width } = u.select;
          if (!(width > 0)) return;
          const min = u.posToVal(left, "x");
          const max = u.posToVal(left + width, "x");
          const nextMin = Math.max(minZ, Math.min(min, max));
          const nextMax = Math.min(maxZ, Math.max(min, max));
          u.setScale("x", { min: nextMin, max: nextMax });
          u.setSelect({ left: 0, width: 0, top: 0, height: 0 }, false);
        },
      ],
    },
  } satisfies uPlot.Plugin;
}

export default function BboxRangePlot({
  z,
  series,
  transitionsZ = [],
  height = 180,
}: {
  z: Float64Array;
  series: RangeSeries;
  transitionsZ?: number[];
  height?: number;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<uPlot | null>(null);
  const resizeObserverRef = useRef<ResizeObserver | null>(null);
  const [cursor, setCursor] = useState<CursorValue | null>(null);
  const [themeKey, setThemeKey] = useState(0);

  const zMin = 1;
  const zMax = Math.max(2, z.length);
  const minLabel = series.minLabel ?? `${series.label} min`;
  const maxLabel = series.maxLabel ?? `${series.label} max`;
  const spanLabel = series.spanLabel ?? "span";

  const displayZ = useMemo(() => Float64Array.from(z, (value) => value + 1), [z]);
  const displayMin = useMemo(
    () => Float64Array.from(series.dataMin, (value) => (Number.isFinite(value) ? value + 1 : value)),
    [series.dataMin],
  );
  const displayTransitionsZ = useMemo(() => transitionsZ.map((value) => value + 1), [transitionsZ]);

  const data = useMemo(() => {
    return [displayZ, displayMin, series.dataMax] as uPlot.AlignedData;
  }, [displayMin, displayZ, series.dataMax]);

  useEffect(() => {
    const el = document.documentElement;
    const observer = new MutationObserver(() => setThemeKey((prev) => prev + 1));
    observer.observe(el, { attributes: true, attributeFilter: ["data-theme"] });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const root = wrapRef.current;
    if (!root) return;

    const create = () => {
      const width = Math.max(240, Math.floor(root.clientWidth));
      const axisColor = cssVar("--color-text-muted", "#64748b");
      const gridColor = cssVar("--color-border", "rgba(148, 163, 184, 0.45)");
      const markerColor = cssVar("--bbox-transition-marker", "#ca8a04");

      const opts: uPlot.Options = {
        width,
        height,
        series: [
          { label: "" },
          { label: minLabel, stroke: series.color, width: 1 },
          { label: maxLabel, stroke: series.color, width: 1 },
        ],
        scales: {
          x: { time: false, min: zMin, max: zMax },
        },
        axes: [
          {
            scale: "x",
            label: "",
            stroke: axisColor,
            grid: { show: true, stroke: gridColor, width: 1 },
            ticks: { stroke: gridColor, width: 1 },
            values: (u, ticks) => ticks.map((v) => String(Math.round(v))),
          },
          {
            scale: "y",
            stroke: axisColor,
            grid: { show: true, stroke: gridColor, width: 1 },
            ticks: { stroke: gridColor, width: 1 },
            values: (u, ticks) => ticks.map((v) => String(Math.round(v))),
          },
        ],
        cursor: {
          focus: { prox: 24 },
          drag: { x: true, y: false },
        },
        select: { show: true, left: 0, top: 0, width: 0, height: 0 },
        plugins: [
          bandFillPlugin(1, 2, "rgba(250, 204, 21, 0.18)"),
          vlinePlugin(displayTransitionsZ, markerColor),
          zoomPlugin({
            minZ: zMin,
            maxZ: zMax,
            reset: () => {
              plotRef.current?.setScale("x", { min: zMin, max: zMax });
            },
          }),
        ],
        hooks: {
          setCursor: [
            (u) => {
              const idx = u.cursor.idx;
              if (idx == null) return;
              const zVal = displayZ[idx] ?? NaN;
              const lo = displayMin[idx] ?? NaN;
              const hi = series.dataMax[idx] ?? NaN;

              if (!Number.isFinite(zVal)) {
                setCursor(null);
                return;
              }
              setCursor({
                z: Math.round(zVal),
                min: Number.isFinite(lo) ? lo : null,
                max: Number.isFinite(hi) ? hi : null,
              });
            },
          ],
        },
      };

      plotRef.current?.destroy();
      plotRef.current = new uPlot(opts, data, root);
    };

    create();

    const ro = new ResizeObserver(() => {
      if (!plotRef.current) return;
      const width = Math.max(240, Math.floor(root.clientWidth));
      plotRef.current.setSize({ width, height });
    });
    ro.observe(root);
    resizeObserverRef.current = ro;

    return () => {
      ro.disconnect();
      plotRef.current?.destroy();
      plotRef.current = null;
    };
  }, [
    data,
    displayMin,
    displayTransitionsZ,
    displayZ,
    height,
    maxLabel,
    minLabel,
    series.color,
    series.dataMax,
    series.dataMin,
    series.label,
    themeKey,
    zMax,
  ]);

  return (
    <div className={styles.plot}>
      <div className={styles.header}>
        <div className={styles.title}>{series.label} bounds</div>
        <div className={styles.hint}>Drag to zoom · Double-click to reset · Wheel to zoom</div>
      </div>
      <div ref={wrapRef} className={styles.canvas} />
      <div className={styles.cursor}>
        {cursor ? (
          cursor.min == null || cursor.max == null ? (
            <span>z={cursor.z} · empty</span>
          ) : (
            <span>
              z={cursor.z} · {minLabel}={Math.round(cursor.min)} · {maxLabel}={Math.round(cursor.max)} · {spanLabel}=
              {Math.round(cursor.max - cursor.min + 1)}
            </span>
          )
        ) : (
          <span>Hover to inspect</span>
        )}
      </div>
    </div>
  );
}
