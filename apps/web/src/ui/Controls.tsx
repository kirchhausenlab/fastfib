import { cloneElement, forwardRef, useId } from "react";
import type { InputHTMLAttributes, ReactElement, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes } from "react";

import { cx } from "../lib/cx";
import styles from "./Controls.module.css";
import { TooltipBubble, tooltipStyles } from "./Tooltip";

function joinIds(...ids: Array<string | undefined>) {
  return ids.filter(Boolean).join(" ") || undefined;
}

type ControlStyleProps = {
  mono?: boolean;
  compact?: boolean;
  invalid?: boolean;
};

type TextInputProps = InputHTMLAttributes<HTMLInputElement> & ControlStyleProps;

export const TextInput = forwardRef<HTMLInputElement, TextInputProps>(function TextInput(
  { mono = false, compact = false, invalid = false, className, ...props },
  ref,
) {
  return (
    <input
      {...props}
      ref={ref}
      className={cx(
        styles.control,
        mono && styles.mono,
        compact && styles.compact,
        invalid && styles.invalid,
        className,
      )}
    />
  );
});

export const NumberInput = forwardRef<HTMLInputElement, TextInputProps>(function NumberInput(props, ref) {
  return <TextInput {...props} ref={ref} type="number" />;
});

type SelectProps = SelectHTMLAttributes<HTMLSelectElement> & ControlStyleProps;

export const Select = forwardRef<HTMLSelectElement, SelectProps>(function Select(
  { mono = false, compact = false, invalid = false, className, ...props },
  ref,
) {
  return (
    <select
      {...props}
      ref={ref}
      className={cx(
        styles.control,
        mono && styles.mono,
        compact && styles.compact,
        invalid && styles.invalid,
        className,
      )}
    />
  );
});

type TextAreaProps = TextareaHTMLAttributes<HTMLTextAreaElement> & Omit<ControlStyleProps, "compact">;

export const TextArea = forwardRef<HTMLTextAreaElement, TextAreaProps>(function TextArea(
  { mono = false, invalid = false, className, ...props },
  ref,
) {
  return (
    <textarea
      {...props}
      ref={ref}
      className={cx(styles.control, styles.textarea, mono && styles.mono, invalid && styles.invalid, className)}
    />
  );
});

export function Field({
  label,
  unit,
  error,
  explanation,
  inline = false,
  className,
  children,
}: {
  label: ReactNode;
  unit?: ReactNode;
  error?: ReactNode;
  explanation?: string;
  /** Put the label to the left of the control instead of above it. */
  inline?: boolean;
  className?: string;
  children: ReactElement;
}) {
  const generatedId = useId();
  const childId = children.props.id ?? generatedId;
  const errorId = error ? `${childId}-error` : undefined;
  const explanationId = explanation ? `${childId}-explanation` : undefined;
  const control = cloneElement(children, {
    id: childId,
    "aria-invalid": error ? true : children.props["aria-invalid"],
    "aria-describedby": joinIds(children.props["aria-describedby"], errorId, explanationId),
  });

  return (
    <div className={cx(styles.field, inline && styles.fieldInline, explanation && tooltipStyles.anchor, className)}>
      <div className={styles.labelRow}>
        <label className={styles.label} htmlFor={childId}>
          {label}
        </label>
        {unit ? <span className={styles.unit}>{unit}</span> : null}
      </div>
      {control}
      {error ? (
        <div id={errorId} className={styles.error}>
          {error}
        </div>
      ) : null}
      {explanation && explanationId ? <TooltipBubble id={explanationId}>{explanation}</TooltipBubble> : null}
    </div>
  );
}

export function Checkbox({
  label,
  explanation,
  className,
  disabled,
  ...props
}: Omit<InputHTMLAttributes<HTMLInputElement>, "type"> & {
  label: ReactNode;
  explanation?: string;
}) {
  const explanationId = useId();
  const checkbox = (
    <label className={cx(styles.check, disabled && styles.checkDisabled, className)}>
      <input
        {...props}
        type="checkbox"
        disabled={disabled}
        aria-describedby={joinIds(props["aria-describedby"], explanation ? explanationId : undefined)}
      />
      <span>{label}</span>
    </label>
  );
  if (!explanation) return checkbox;

  return (
    <span className={cx(styles.checkWrap, tooltipStyles.anchor)}>
      {checkbox}
      <TooltipBubble id={explanationId}>{explanation}</TooltipBubble>
    </span>
  );
}

export function SegmentedControl<T extends string>({
  value,
  options,
  onChange,
  label,
  className,
}: {
  value: T;
  options: ReadonlyArray<{ value: T; label: string; disabled?: boolean; explanation?: string }>;
  onChange: (value: T) => void;
  label: string;
  className?: string;
}) {
  return (
    <div className={cx(styles.segmented, className)} role="radiogroup" aria-label={label}>
      {options.map((option) => (
        <SegmentOption
          key={option.value}
          active={value === option.value}
          disabled={option.disabled}
          explanation={option.explanation}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </SegmentOption>
      ))}
    </div>
  );
}

function SegmentOption({
  active,
  disabled,
  explanation,
  onClick,
  children,
}: {
  active: boolean;
  disabled?: boolean;
  explanation?: string;
  onClick: () => void;
  children: ReactNode;
}) {
  const explanationId = useId();
  return (
    <span className={cx(styles.segmentWrap, explanation && tooltipStyles.anchor)}>
      <button
        type="button"
        role="radio"
        aria-checked={active}
        aria-describedby={explanation ? explanationId : undefined}
        disabled={disabled}
        className={cx(styles.segment, active && styles.segmentActive)}
        onClick={onClick}
      >
        {children}
      </button>
      {explanation ? <TooltipBubble id={explanationId}>{explanation}</TooltipBubble> : null}
    </span>
  );
}
