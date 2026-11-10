import { forwardRef } from "react";
import type { ButtonHTMLAttributes, ReactNode } from "react";

import { cx } from "../lib/cx";
import styles from "./Button.module.css";

type ButtonVariant = "primary" | "secondary" | "quiet" | "danger";
type ButtonSize = "compact" | "default";

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
  size?: ButtonSize;
  busy?: boolean;
};

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = "secondary", size = "default", busy = false, disabled, className, children, type = "button", ...props },
  ref,
) {
  return (
    <button
      {...props}
      ref={ref}
      type={type}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      className={cx(styles.button, styles[variant], size !== "default" && styles[size], className)}
    >
      {busy ? <span className={styles.spinner} aria-hidden="true" /> : null}
      <span className={styles.content}>{children}</span>
    </button>
  );
});

type IconButtonProps = Omit<ButtonProps, "aria-label"> & {
  label: string;
  children: ReactNode;
};

export const IconButton = forwardRef<HTMLButtonElement, IconButtonProps>(function IconButton(
  { label, title, className, children, ...props },
  ref,
) {
  return (
    <Button {...props} ref={ref} aria-label={label} title={title ?? label} className={cx(styles.iconOnly, className)}>
      {children}
    </Button>
  );
});
