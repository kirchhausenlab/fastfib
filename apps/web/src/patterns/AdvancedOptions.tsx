import type { ReactNode } from "react";

import { Button } from "../ui/Button";
import { Disclosure } from "../ui/Layout";
import styles from "./Workflow.module.css";

export function AdvancedOptions({
  isDefault,
  onRestoreDefaults,
  disabled,
  children,
}: {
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
