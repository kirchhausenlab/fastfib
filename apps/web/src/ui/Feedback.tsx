import type { HTMLAttributes, ReactNode } from "react";

import { cx } from "../lib/cx";
import styles from "./Feedback.module.css";

export type Tone = "neutral" | "accent" | "success" | "warning" | "danger";

export function Badge({
  tone = "neutral",
  className,
  children,
}: {
  tone?: Tone;
  className?: string;
  children: ReactNode;
}) {
  return <span className={cx(styles.badge, tone !== "neutral" && styles[tone], className)}>{children}</span>;
}

export function Alert({
  tone = "neutral",
  className,
  children,
  ...props
}: HTMLAttributes<HTMLDivElement> & { tone?: Tone }) {
  const toneClass =
    tone === "neutral"
      ? undefined
      : tone === "accent"
        ? undefined
        : styles[`alert${tone[0].toUpperCase()}${tone.slice(1)}`];
  return (
    <div {...props} className={cx(styles.alert, toneClass, className)}>
      {children}
    </div>
  );
}

export function Progress({
  value,
  max = 100,
  label,
  className,
}: {
  value: number;
  max?: number;
  label: string;
  className?: string;
}) {
  const pct = max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  return (
    <div
      className={cx(styles.progress, className)}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={max}
      aria-valuenow={value}
    >
      <div className={styles.progressFill} style={{ width: `${pct}%` }} />
    </div>
  );
}

export function EmptyState({ children }: { children: ReactNode }) {
  return <div className={styles.empty}>{children}</div>;
}
