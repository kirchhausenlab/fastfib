import type { ReactNode } from "react";

import { Button } from "../ui/Button";
import { Disclosure } from "../ui/Layout";
import styles from "./Workflow.module.css";

/** The collapsed "Advanced options" of a workflow, ending with a button that puts every option back to its default. */
export function AdvancedOptions({
  isDefault,
  onRestoreDefaults,
  disabled,
  children,
}: {
  /** Every option holds its default value. */
  isDefault: boolean;
  onRestoreDefaults: () => void;
  disabled?: boolean;
  children: ReactNode;
}) {
  return (
    <Disclosure title="Advanced options">
      {children}
      <div className={styles.restoreDefaults}>
        <Button variant="secondary" disabled={disabled || isDefault} onClick={onRestoreDefaults}>
          Restore defaults
        </Button>
      </div>
    </Disclosure>
  );
}
