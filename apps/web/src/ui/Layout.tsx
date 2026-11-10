import type { HTMLAttributes, ReactNode } from "react";

import { cx } from "../lib/cx";
import styles from "./Layout.module.css";

export function Page({
  title,
  actions,
  wide = false,
  className,
  children,
}: {
  title?: string;
  actions?: ReactNode;
  wide?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={cx(styles.page, wide && styles.pageWide, className)}>
      {title || actions ? (
        <header className={styles.pageHeader}>
          {title ? <h1 className={styles.pageTitle}>{title}</h1> : <span />}
          {actions}
        </header>
      ) : null}
      {children}
    </div>
  );
}

export function Panel({
  title,
  actions,
  collapsed = false,
  className,
  bodyClassName,
  children,
  ...props
}: Omit<HTMLAttributes<HTMLElement>, "title"> & {
  title?: ReactNode;
  actions?: ReactNode;
  /** Show only the header. */
  collapsed?: boolean;
  bodyClassName?: string;
}) {
  return (
    <section {...props} className={cx(styles.panel, collapsed && styles.panelCollapsed, className)}>
      {title || actions ? (
        <header className={styles.panelHeader}>
          {title ? <h2 className={styles.panelTitle}>{title}</h2> : <span />}
          {actions}
        </header>
      ) : null}
      {collapsed ? null : <div className={cx(styles.panelBody, bodyClassName)}>{children}</div>}
    </section>
  );
}

export function Section({
  title,
  actions,
  className,
  children,
}: {
  title?: ReactNode;
  actions?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section className={cx(styles.section, className)}>
      {title || actions ? (
        <header className={styles.sectionHeader}>
          {title ? <h3 className={styles.sectionTitle}>{title}</h3> : <span />}
          {actions}
        </header>
      ) : null}
      {children}
    </section>
  );
}

export function ActionBar({
  align = "end",
  className,
  children,
}: {
  align?: "end" | "center";
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={cx(styles.actionBar, align === "center" && styles.actionBarCenter, className)}>{children}</div>
  );
}

export function PathDisplay({
  value,
  emptyLabel = "Not selected",
  className,
}: {
  value?: string | null;
  emptyLabel?: string;
  className?: string;
}) {
  return <div className={cx(styles.path, !value && styles.pathEmpty, className)}>{value || emptyLabel}</div>;
}

export function Disclosure({
  title = "Advanced",
  className,
  children,
}: {
  title?: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <details className={cx(styles.disclosure, className)}>
      <summary className={styles.disclosureSummary}>{title}</summary>
      <div className={styles.disclosureBody}>{children}</div>
    </details>
  );
}
