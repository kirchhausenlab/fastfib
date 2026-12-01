import { useEffect, useState } from "react";
import type { ReactNode } from "react";

import { Button } from "../ui/Button";
import { Badge } from "../ui/Feedback";
import { Panel } from "../ui/Layout";
import styles from "./Workflow.module.css";

type ValidationItem = {
  key: string;
  title: string;
  valid: boolean;
  path?: string | null;
  paths?: string[];
  meta?: ReactNode;
  reasons?: string[];
};

export function ValidationSummary({
  valid,
  title = "Validation",
  reasons = [],
  items,
  actions,
  defaultCollapsed = false,
}: {
  valid: boolean;
  title?: string;
  reasons?: string[];
  items: ValidationItem[];
  actions?: ReactNode;
  /** Start collapsed (the items are checked; the page goes on to its settings). */
  defaultCollapsed?: boolean;
}) {
  const [collapsed, setCollapsed] = useState(defaultCollapsed);
  useEffect(() => {
    if (!valid || !defaultCollapsed) setCollapsed(false);
  }, [defaultCollapsed, valid]);
  return (
    <Panel
      title={
        <span className={styles.validationHeading}>
          {title}
          {/* Show Invalid in the header when collapsed or when every item passed but the whole did not. */}
          {!valid && (collapsed || items.every((item) => item.valid)) ? <Badge tone="danger">Invalid</Badge> : null}
        </span>
      }
      actions={
        <div className={styles.validationActions}>
          {actions}
          <Button variant="quiet" size="compact" aria-expanded={!collapsed} onClick={() => setCollapsed(!collapsed)}>
            {collapsed ? "Expand" : "Collapse"}
          </Button>
        </div>
      }
      collapsed={collapsed}
    >
      {reasons.length > 0 ? <ReasonList reasons={reasons} /> : null}
      <div className={styles.validationList}>
        {items.map((item) => (
          <div key={item.key} className={styles.validationItem}>
            <div className={styles.validationItemTop}>
              <div className={styles.validationItemTitle}>{item.title}</div>
              <Badge tone={item.valid ? "success" : "danger"}>{item.valid ? "Valid" : "Invalid"}</Badge>
            </div>
            {item.path ? <div className={styles.validationPath}>{item.path}</div> : null}
            {item.paths?.map((path) => (
              <div key={path} className={styles.validationPath}>
                {path}
              </div>
            ))}
            {item.meta ? <div className={styles.validationMeta}>{item.meta}</div> : null}
            {item.reasons && item.reasons.length > 0 ? <ReasonList reasons={item.reasons} /> : null}
          </div>
        ))}
      </div>
    </Panel>
  );
}

function ReasonList({ reasons }: { reasons: string[] }) {
  return (
    <ul className={styles.reasons}>
      {reasons.map((reason, index) => (
        <li key={`${index}-${reason}`}>{reason}</li>
      ))}
    </ul>
  );
}
