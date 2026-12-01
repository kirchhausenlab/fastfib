import type { ReactNode } from "react";

import { Button } from "../ui/Button";
import { ActionBar, Panel, PathDisplay } from "../ui/Layout";
import { Tooltip } from "../ui/Tooltip";
import styles from "./Workflow.module.css";

export type DetectorRole = "primary" | "secondary";

export type DetectorSet = {
  id: string;
  primaryPath: string | null;
  secondaryPath: string | null;
};

export const DETECTOR_LABELS: Record<DetectorRole, string> = {
  primary: "Primary detector (SE / InLens)",
  secondary: "Secondary detector (BSE / ESB)",
};

const DETECTOR_ROLES: Array<{ role: DetectorRole; title: string }> = [
  { role: "primary", title: DETECTOR_LABELS.primary },
  { role: "secondary", title: "Secondary detector (BSE / ESB, optional)" },
];

export function detectorSetTitle(index: number, count: number): string {
  return count > 1 ? `Set of paired detectors ${index + 1}` : "Set of paired detectors";
}

export function DetectorSetsInput({
  sets,
  explanations,
  onChoose,
  onClear,
  onRemove,
  onAdd,
  options,
  validating = false,
  onValidate,
  secondaryRequired = false,
  setTitle = detectorSetTitle,
  minSets = 1,
  addLabel = "Add detector set",
}: {
  sets: DetectorSet[];
  explanations: Record<DetectorRole, string>;
  onChoose: (setId: string, role: DetectorRole) => void;
  onClear: (setId: string) => void;
  onRemove?: (setId: string) => void;
  onAdd?: () => void;
  options?: ReactNode;
  validating?: boolean;
  onValidate?: () => void;
  secondaryRequired?: boolean;
  setTitle?: (index: number, count: number) => string;
  minSets?: number;
  addLabel?: string;
}) {
  const roles = DETECTOR_ROLES.map((item) =>
    item.role === "secondary" && secondaryRequired ? { ...item, title: DETECTOR_LABELS.secondary } : item,
  );
  return (
    <>
      <div className={styles.stack}>
        {sets.map((set, index) => (
          <Panel
            key={set.id}
            title={setTitle(index, sets.length)}
            className={styles.datasetCard}
            actions={
              <div className={styles.datasetCardActions}>
                <Button
                  variant="quiet"
                  size="compact"
                  disabled={!set.primaryPath && !set.secondaryPath}
                  onClick={() => onClear(set.id)}
                >
                  Clear
                </Button>
                {onRemove && sets.length > minSets ? (
                  <Button variant="quiet" size="compact" onClick={() => onRemove(set.id)}>
                    Remove
                  </Button>
                ) : null}
              </div>
            }
          >
            <div className={styles.datasetFields}>
              {roles.map(({ role, title }) => (
                <Tooltip key={role} content={explanations[role]} block>
                  <div className={styles.datasetField}>
                    <div className={styles.datasetLabel}>{title}</div>
                    <div className={styles.datasetControl}>
                      <Button variant="secondary" onClick={() => onChoose(set.id, role)}>
                        Choose directory
                      </Button>
                      <PathDisplay value={role === "primary" ? set.primaryPath : set.secondaryPath} />
                    </div>
                  </div>
                </Tooltip>
              ))}
            </div>
          </Panel>
        ))}
      </div>
      <ActionBar>
        {onAdd ? (
          <Button variant="secondary" onClick={onAdd}>
            {addLabel}
          </Button>
        ) : null}
        {options}
        {onValidate ? (
          <Button variant="primary" busy={validating} onClick={onValidate}>
            Validate
          </Button>
        ) : null}
      </ActionBar>
    </>
  );
}
