import { Button } from "../ui/Button";
import { TextInput } from "../ui/Controls";
import { PathDisplay } from "../ui/Layout";
import { Tooltip } from "../ui/Tooltip";
import styles from "./Workflow.module.css";

export function OutputDirectory({
  value,
  disabled,
  onChoose,
  explanation = "Choose the parent folder for the generated output folders.",
}: {
  value?: string | null;
  disabled?: boolean;
  onChoose: () => void;
  explanation?: string;
}) {
  return (
    <div className={styles.datasetControl}>
      <Tooltip content={explanation}>
        <Button variant="secondary" disabled={disabled} onClick={onChoose}>
          Choose save directory
        </Button>
      </Tooltip>
      <PathDisplay value={value} />
    </div>
  );
}

type OutputMapRow = {
  key: string;
  source: string;
  value: string;
  label: string;
  disabled?: boolean;
  explanation?: string;
  onChange: (value: string) => void;
};

export function OutputMap({ rows }: { rows: OutputMapRow[] }) {
  return (
    <div className={styles.outputMap}>
      {rows.map((row) => (
        <Tooltip key={row.key} content={row.explanation ?? "Set the folder name to create for this output."} block>
          <label className={styles.outputRow}>
            <span className={styles.outputWord}>Save</span>
            <span className={styles.outputSource}>{row.source}</span>
            <span className={styles.outputWord}>to</span>
            <TextInput
              value={row.value}
              disabled={row.disabled}
              aria-label={row.label}
              onChange={(event) => row.onChange(event.target.value)}
            />
          </label>
        </Tooltip>
      ))}
    </div>
  );
}
