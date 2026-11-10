import BboxRangePlot from "../../components/BboxRangePlot";
import { Button } from "../../ui/Button";
import { Alert } from "../../ui/Feedback";
import { Panel } from "../../ui/Layout";

import type { BboxAnalysisState, BboxDerived } from "./types";
import { formatDurationMs } from "../../lib/format";
import styles from "./BboxAnalysisPanel.module.css";

function progressText(analysis: BboxAnalysisState): string | null {
  if (analysis.status) {
    const elapsed = analysis.status.finishedAtMs
      ? formatDurationMs(analysis.status.finishedAtMs - analysis.status.createdAtMs)
      : `elapsed ${formatDurationMs(analysis.status.nowMs - analysis.status.createdAtMs)}`;
    return `${analysis.status.status} · ${analysis.status.processed}/${analysis.status.total} · ${analysis.status.finishedAtMs ? `in ${elapsed}` : elapsed}`;
  }
  if (analysis.jobId) {
    return "Starting…";
  }
  return null;
}

function sourceText(analysis: BboxAnalysisState): string | null {
  const status = analysis.status;
  if (!status) return null;
  if (status.source === "metadata") return `Source: Fibics XML metadata · cval=${status.cval}`;
  if (status.source === "reduced") {
    const shape = status.reducedShape2d ? ` [${status.reducedShape2d[1]}, ${status.reducedShape2d[0]}]` : "";
    const margin = status.safetyMarginReducedPx ?? 0;
    return `Source: reduced TIFF pages${shape} · approximate · ${margin}px reduced-page safety margin`;
  }
  if (status.source === "full") return "Source: full-resolution TIFF pages · streaming read";
  return "Detecting TIFF analysis source…";
}

export default function BboxAnalysisPanel({
  analysis,
  derived,
  onCancel,
}: {
  analysis: BboxAnalysisState;
  derived: BboxDerived | null;
  onCancel: () => Promise<void>;
}) {
  if (!analysis.jobId && !analysis.error) return null;

  const progress = progressText(analysis);
  const source = sourceText(analysis);

  return (
    <Panel
      title="Bounding box analysis"
      aria-label="Bounding box analysis status"
      actions={
        analysis.running ? (
          <Button variant="secondary" size="compact" onClick={() => void onCancel()}>
            Cancel
          </Button>
        ) : null
      }
    >
      {progress ? <div className={styles.status}>{progress}</div> : null}
      {source ? <div className={styles.source}>{source}</div> : null}
      {analysis.error ? (
        <Alert tone="danger" role="alert">
          {analysis.error}
        </Alert>
      ) : null}

      {derived ? (
        <div className={styles.plots} aria-label="Bounding box plots">
          <BboxRangePlot
            z={derived.z}
            transitionsZ={derived.transitions}
            series={{
              label: "X",
              color: "rgba(56, 189, 248, 0.95)",
              dataMin: derived.xMin,
              dataMax: derived.xMax,
              minLabel: "X min",
              maxLabel: "X max",
              spanLabel: "bbox width",
            }}
          />
          <BboxRangePlot
            z={derived.z}
            transitionsZ={derived.transitions}
            series={{
              label: "Y",
              color: "rgba(56, 189, 248, 0.95)",
              dataMin: derived.yMin,
              dataMax: derived.yMax,
              minLabel: "Y min",
              maxLabel: "Y max",
              spanLabel: "bbox height",
            }}
          />
        </div>
      ) : null}
    </Panel>
  );
}
