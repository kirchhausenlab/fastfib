import { Button } from "../ui/Button";
import { Dialog } from "../ui/Dialog";
import { Alert } from "../ui/Feedback";
import styles from "./Workflow.module.css";

export function OverwriteDialog({
  open,
  paths,
  busy,
  onCancel,
  onConfirm,
}: {
  open: boolean;
  paths: string[];
  busy: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  return (
    <Dialog
      open={open}
      title="Replace existing outputs?"
      onClose={onCancel}
      footer={
        <>
          <Button variant="secondary" disabled={busy} onClick={onCancel}>
            Cancel
          </Button>
          <Button variant="danger" busy={busy} onClick={onConfirm}>
            Replace outputs
          </Button>
        </>
      }
    >
      <Alert tone="warning">Existing output folders and their records in fastfib/ will be deleted and recreated.</Alert>
      <ul className={styles.overwriteList}>
        {paths.map((path) => (
          <li key={path}>{path}</li>
        ))}
      </ul>
    </Dialog>
  );
}
