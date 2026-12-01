import { cloneElement, forwardRef, useId, useRef } from "react";
import type {
  InputHTMLAttributes,
  KeyboardEvent,
  ReactElement,
  ReactNode,
  SelectHTMLAttributes,
  TextareaHTMLAttributes,
} from "react";

import { cx } from "../lib/cx";
import styles from "./Controls.module.css";
import { TooltipBubble, tooltipStyles } from "./Tooltip";
import type { TooltipAlign } from "./Tooltip";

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
  tooltipAlign = "left",
  className,
}: {
  value: T;
  options: ReadonlyArray<{ value: T; label: string; disabled?: boolean; explanation?: string }>;
  onChange: (value: T) => void;
  label: string;
  tooltipAlign?: TooltipAlign;
  className?: string;
}) {
  const buttonRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const activeEnabledIndex = options.findIndex((option) => option.value === value && !option.disabled);
  const firstEnabledIndex = options.findIndex((option) => !option.disabled);
  const tabbableIndex = activeEnabledIndex >= 0 ? activeEnabledIndex : firstEnabledIndex;

  const moveFocus = (currentIndex: number, step: 1 | -1 | "first" | "last") => {
    const enabledIndices = options.flatMap((option, idx) => (option.disabled ? [] : [idx]));
    if (enabledIndices.length === 0) return;
    let targetIndex: number;
    if (step === "first") {
      targetIndex = enabledIndices[0];
    } else if (step === "last") {
      targetIndex = enabledIndices[enabledIndices.length - 1];
    } else {
      const pos = enabledIndices.indexOf(currentIndex);
      const nextPos = pos < 0 ? 0 : (pos + step + enabledIndices.length) % enabledIndices.length;
      targetIndex = enabledIndices[nextPos];
    }
    const targetOption = options[targetIndex];
    if (!targetOption) return;
    if (targetOption.value !== value) onChange(targetOption.value);
    buttonRefs.current[targetIndex]?.focus();
  };

  return (
    <div className={cx(styles.segmented, className)} role="radiogroup" aria-label={label}>
      {options.map((option, index) => (
        <SegmentOption
          key={option.value}
          buttonRef={(el) => {
            buttonRefs.current[index] = el;
          }}
          active={value === option.value}
          tabIndex={index === tabbableIndex ? 0 : -1}
          disabled={option.disabled}
          explanation={option.explanation}
          tooltipAlign={tooltipAlign}
          onClick={() => onChange(option.value)}
          onKeyDown={(event) => {
            if (event.key === "ArrowRight" || event.key === "ArrowDown") {
              event.preventDefault();
              moveFocus(index, 1);
            } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
              event.preventDefault();
              moveFocus(index, -1);
            } else if (event.key === "Home") {
              event.preventDefault();
              moveFocus(index, "first");
            } else if (event.key === "End") {
              event.preventDefault();
              moveFocus(index, "last");
            }
          }}
        >
          {option.label}
        </SegmentOption>
      ))}
    </div>
  );
}

function SegmentOption({
  buttonRef,
  active,
  tabIndex,
  disabled,
  explanation,
  tooltipAlign,
  onClick,
  onKeyDown,
  children,
}: {
  buttonRef: (el: HTMLButtonElement | null) => void;
  active: boolean;
  tabIndex: number;
  disabled?: boolean;
  explanation?: string;
  tooltipAlign: TooltipAlign;
  onClick: () => void;
  onKeyDown: (event: KeyboardEvent<HTMLButtonElement>) => void;
  children: ReactNode;
}) {
  const explanationId = useId();
  return (
    <span className={cx(styles.segmentWrap, explanation && tooltipStyles.anchor)}>
      <button
        ref={buttonRef}
        type="button"
        role="radio"
        aria-checked={active}
        tabIndex={tabIndex}
        aria-describedby={explanation ? explanationId : undefined}
        disabled={disabled}
        className={cx(styles.segment, active && styles.segmentActive)}
        onClick={onClick}
        onKeyDown={onKeyDown}
      >
        {children}
      </button>
      {explanation ? (
        <TooltipBubble id={explanationId} align={tooltipAlign}>
          {explanation}
        </TooltipBubble>
      ) : null}
    </span>
  );
}
