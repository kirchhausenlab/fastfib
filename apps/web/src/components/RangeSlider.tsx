import { useMemo, useRef } from "react";

import { cx } from "../lib/cx";
import styles from "./RangeSlider.module.css";
import { clampInt } from "../lib/format";

type Thumb = "start" | "end";

type IntegerRange = { start: number; end: number };

function valueFromClientX(track: HTMLDivElement, clientX: number, max: number): number {
  const rect = track.getBoundingClientRect();
  if (!(rect.width > 0)) return 0;
  const ratio = (clientX - rect.left) / rect.width;
  return clampInt(ratio * max, 0, max);
}

export default function RangeSlider({
  max,
  value,
  minRange = 1,
  markers = [],
  disabled = false,
  ariaLabel,
  startAriaLabel,
  endAriaLabel,
  startAriaValueOffset = 0,
  endAriaValueOffset = 0,
  onChange,
}: {
  max: number;
  value: IntegerRange;
  minRange?: number;
  markers?: number[];
  disabled?: boolean;
  ariaLabel: string;
  startAriaLabel: string;
  endAriaLabel: string;
  startAriaValueOffset?: number;
  endAriaValueOffset?: number;
  onChange: (next: IntegerRange) => void;
}) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<{ thumb: Thumb; pointerId: number } | null>(null);

  const safe = useMemo(() => {
    const safeMax = Math.max(1, Math.floor(max));
    const safeMinRange = clampInt(minRange, 1, safeMax);
    const start = clampInt(value.start, 0, safeMax - safeMinRange);
    const end = clampInt(value.end, start + safeMinRange, safeMax);
    return { max: safeMax, minRange: safeMinRange, start, end };
  }, [max, minRange, value.end, value.start]);

  const markerPath = useMemo(() => {
    // Keep every transition at its original coordinate. A single SVG path gives
    // all lines one stroke/color without moving or coalescing nearby values.
    return markers
      .filter((marker) => Number.isFinite(marker) && marker > 0 && marker < safe.max)
      .map((marker) => `M ${marker} 0 V 20`)
      .join(" ");
  }, [markers, safe.max]);

  const startPercent = (safe.start / safe.max) * 100;
  const endPercent = (safe.end / safe.max) * 100;

  const apply = (thumb: Thumb, nextValue: number) => {
    if (disabled) return;

    if (thumb === "start") {
      onChange({
        start: clampInt(nextValue, 0, safe.end - safe.minRange),
        end: safe.end,
      });
      return;
    }

    onChange({
      start: safe.start,
      end: clampInt(nextValue, safe.start + safe.minRange, safe.max),
    });
  };

  const chooseThumb = (at: number): Thumb => {
    const distanceToStart = Math.abs(at - safe.start);
    const distanceToEnd = Math.abs(at - safe.end);
    return distanceToStart <= distanceToEnd ? "start" : "end";
  };

  const onKey = (thumb: Thumb, event: React.KeyboardEvent<HTMLButtonElement>) => {
    if (disabled) return;
    const current = thumb === "start" ? safe.start : safe.end;
    let next: number | null = null;

    if (event.key === "ArrowLeft" || event.key === "ArrowDown") next = current - 1;
    else if (event.key === "ArrowRight" || event.key === "ArrowUp") next = current + 1;
    else if (event.key === "PageDown") next = current - 10;
    else if (event.key === "PageUp") next = current + 10;
    else if (event.key === "Home") {
      next = thumb === "start" ? 0 : safe.start + safe.minRange;
    } else if (event.key === "End") {
      next = thumb === "start" ? safe.end - safe.minRange : safe.max;
    }

    if (next == null) return;
    event.preventDefault();
    apply(thumb, next);
  };

  return (
    <div
      ref={trackRef}
      className={cx(styles.slider, disabled && styles.disabled)}
      onPointerDown={(event) => {
        if (disabled) return;
        const track = trackRef.current;
        if (!track) return;

        const target = event.target as HTMLElement | null;
        const rawValue = valueFromClientX(track, event.clientX, safe.max);
        const thumb =
          target?.dataset.thumb === "start" || target?.dataset.thumb === "end"
            ? (target.dataset.thumb as Thumb)
            : chooseThumb(rawValue);

        dragRef.current = { thumb, pointerId: event.pointerId };
        track.setPointerCapture(event.pointerId);
        apply(thumb, rawValue);
      }}
      onPointerMove={(event) => {
        if (disabled) return;
        const track = trackRef.current;
        const drag = dragRef.current;
        if (!track || !drag || drag.pointerId !== event.pointerId) return;
        apply(drag.thumb, valueFromClientX(track, event.clientX, safe.max));
      }}
      onPointerUp={(event) => {
        const track = trackRef.current;
        const drag = dragRef.current;
        if (!track || !drag || drag.pointerId !== event.pointerId) return;
        dragRef.current = null;
        track.releasePointerCapture(event.pointerId);
      }}
      onPointerCancel={(event) => {
        const track = trackRef.current;
        const drag = dragRef.current;
        if (!track || !drag || drag.pointerId !== event.pointerId) return;
        dragRef.current = null;
        track.releasePointerCapture(event.pointerId);
      }}
      style={
        {
          ["--range-start" as never]: `${startPercent}%`,
          ["--range-end" as never]: `${endPercent}%`,
        } as React.CSSProperties
      }
      aria-label={ariaLabel}
      role="group"
    >
      <div className={styles.rail} aria-hidden="true" />
      <div className={styles.fill} aria-hidden="true" />
      {markerPath ? (
        <svg
          className={styles.markers}
          viewBox={`0 0 ${safe.max} 20`}
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <path d={markerPath} vectorEffect="non-scaling-stroke" />
        </svg>
      ) : null}

      <button
        type="button"
        className={styles.thumb}
        data-thumb="start"
        aria-label={startAriaLabel}
        role="slider"
        aria-orientation="horizontal"
        aria-valuemin={startAriaValueOffset}
        aria-valuemax={safe.end - safe.minRange + startAriaValueOffset}
        aria-valuenow={safe.start + startAriaValueOffset}
        aria-disabled={disabled}
        onKeyDown={(event) => onKey("start", event)}
      />
      <button
        type="button"
        className={styles.thumb}
        data-thumb="end"
        aria-label={endAriaLabel}
        role="slider"
        aria-orientation="horizontal"
        aria-valuemin={safe.start + safe.minRange + endAriaValueOffset}
        aria-valuemax={safe.max + endAriaValueOffset}
        aria-valuenow={safe.end + endAriaValueOffset}
        aria-disabled={disabled}
        onKeyDown={(event) => onKey("end", event)}
      />
    </div>
  );
}
