import { useState } from "react";

import { formatAxes } from "../lib/axes";
import type { AlignJobSummary, DenoiseJobSummary, JobSummary, JobStatus, PretrainJobSummary } from "../api/jobs";
import { Button } from "../ui/Button";
import { Alert, Badge, Progress } from "../ui/Feedback";
import type { Tone } from "../ui/Feedback";
import styles from "./ActivityPanel.module.css";
import { formatDurationMs } from "../lib/format";

export default function JobActivityItem({
  job,
  nowMs,
  queuePosition,
  onStop,
  onRemove,
  onResume,
}: {
  job: JobSummary;
  /** The server's clock when it listed the job: its timestamps are the server's, not this browser's. */
  nowMs: number;
  queuePosition: number | null;
  onStop: () => Promise<void>;
  onRemove: () => Promise<void>;
  /** Continue a stopped or failed Pretrain job. */
  onResume?: () => Promise<void>;
}) {
  // The action under way (Stop, Remove, Close or Resume) and why the last one failed.
  const [action, setAction] = useState<{ busy: "stop" | "remove" | "resume" | null; error: string | null }>({
    busy: null,
    error: null,
  });
  const resumable = job.type === "pretrain" && (job.status === "failed" || job.status === "halted") && onResume;
  const runAction = async (name: "stop" | "remove" | "resume", perform: () => Promise<void>) => {
    setAction({ busy: name, error: null });
    try {
      await perform();
      setAction({ busy: null, error: null });
    } catch (error) {
      setAction({ busy: null, error: error instanceof Error ? error.message : "Unknown error" });
    }
  };
  // Staged jobs (align, denoise) report a weighted fraction and their own remaining-time estimates.
  const staged = isStagedJob(job) && typeof job.fraction === "number" ? job : null;
  const pctValue = staged
    ? Math.floor((staged.fraction ?? 0) * 100)
    : job.total > 0
      ? Math.round((job.processed / job.total) * 100)
      : 0;
  const now = nowMs;
  const runtimeStartMs = job.startedAtMs ?? job.createdAtMs;
  const elapsedMs = (job.finishedAtMs ?? now) - runtimeStartMs;
  const elapsedText = formatDurationMs(elapsedMs);
  const waitingText = formatDurationMs(now - job.createdAtMs);
  const remainingText = staged
    ? staged.etaSeconds !== null
      ? `~${formatDurationMs(staged.etaSeconds * 1000)} left`
      : staged.stageEtaSeconds !== null
        ? `~${formatDurationMs(staged.stageEtaSeconds * 1000)} left in this stage`
        : null
    : job.type === "neuroglancer-convert"
      ? job.status === "running" && job.etaSeconds !== null
        ? `~${formatDurationMs(job.etaSeconds * 1000)} left`
        : null
      : estimateRemaining(job.status, elapsedMs, job.processed, job.total);
  const doneText = staged
    ? `stage ${Math.min(job.processed + (job.status === "running" ? 1 : 0), job.total)}/${job.total}`
    : job.type === "neuroglancer-convert"
      ? `${formatBytes(job.processed)} / ${formatBytes(job.total)}`
      : job.total > 0
        ? `${job.processed}/${job.total}`
        : `${job.processed}`;
  const currentText = [job.current ?? job.status, staged?.step].filter(Boolean).join(" · ");
  const title = getJobTitle(job);
  const details = getJobDetails(job, doneText, pctValue);

  return (
    <article className={styles.job} aria-label={`${title} job: ${job.status}`}>
      <div className={styles.jobTop}>
        <div className={styles.jobIdentity}>
          <div className={styles.jobTitle}>{title}</div>
          <Badge tone={jobStatusTone(job.status)}>{job.status}</Badge>
        </div>
        {job.status === "running" ? (
          <Button
            className={styles.jobAction}
            size="compact"
            variant="danger"
            busy={action.busy === "stop"}
            onClick={() => void runAction("stop", onStop)}
          >
            Stop
          </Button>
        ) : job.status === "queued" ? (
          <Button
            className={styles.jobAction}
            size="compact"
            variant="quiet"
            busy={action.busy === "remove"}
            onClick={() => void runAction("remove", onRemove)}
          >
            Remove
          </Button>
        ) : (
          <div className={styles.jobActions}>
            {resumable ? (
              <Button
                size="compact"
                variant="secondary"
                busy={action.busy === "resume"}
                disabled={action.busy !== null}
                onClick={() => void runAction("resume", onResume)}
              >
                Resume
              </Button>
            ) : null}
            <Button
              size="compact"
              variant="quiet"
              busy={action.busy === "remove"}
              disabled={action.busy !== null}
              onClick={() => void runAction("remove", onRemove)}
            >
              Close
            </Button>
          </div>
        )}
      </div>

      <div className={styles.jobMeta}>
        {job.status === "queued" ? (
          <span>
            {queuePosition === 1 ? "Next" : `Queue ${queuePosition ?? "—"}`} · {waitingText}
          </span>
        ) : staged ? (
          <span>
            {pctValue}% · {elapsedText}
            {remainingText ? ` · ${remainingText}` : ""}
          </span>
        ) : job.total > 0 ? (
          <span>
            {doneText} · {pctValue}% · {elapsedText}
            {remainingText ? ` · ${remainingText}` : ""}
          </span>
        ) : (
          <span>{elapsedText}</span>
        )}
        <span className={styles.jobCurrent}>{currentText}</span>
      </div>

      {job.status !== "queued" && staged ? (
        <Progress value={Math.round((staged.fraction ?? 0) * 1000)} max={1000} label={`${title} progress`} />
      ) : job.status !== "queued" && job.total > 0 ? (
        <Progress value={job.processed} max={job.total} label={`${title} progress`} />
      ) : null}

      {job.error ? (
        <Alert tone="danger" role="alert">
          {job.error}
        </Alert>
      ) : null}

      {action.error ? (
        <Alert tone="danger" role="alert">
          {action.error}
        </Alert>
      ) : null}

      {job.type === "align" && Object.keys(job.warnings).length > 0 ? (
        <Alert tone="warning">
          Finished with warnings; review the slices in the run record (status.json):
          <ul className={styles.warningList}>
            {Object.entries(job.warnings).map(([name, count]) => (
              <li key={name}>{describeAlignWarning(name, count)}</li>
            ))}
          </ul>
        </Alert>
      ) : null}

      {job.type === "denoise" && job.warnings.length > 0 ? (
        <Alert tone="warning">
          Finished with warnings:
          <ul className={styles.warningList}>
            {job.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </Alert>
      ) : null}

      <details className={styles.details}>
        <summary>Details</summary>
        <pre>{details.join("\n")}</pre>
      </details>
    </article>
  );
}

const ALIGN_WARNINGS: Record<string, string> = {
  unresolved_rigid: "Slice pairs not matched (left unshifted)",
  adjacent_shifts_overruled: "Neighbour matches more than 1 px from the final placement",
  deformations_withheld: "Deformation corrections withheld",
  deformation_fit_failed: "Deformation fits failed (rigid placement kept)",
  fine_fit_failed: "Fine fits failed",
  fields_at_search_boundary: "Deformation fields at the search limit",
  row_errors_recomputed_on_cpu: "Error measurements redone on the CPU (a GPU ran out of memory; same result, slower)",
  lowest_error_failed: "Matches left at their first estimate (the lowest-error step could not be made)",
  two_away_check_skipped: "Corrected slices not checked against the slices two away",
};

function describeAlignWarning(name: string, count: number): string {
  return `${ALIGN_WARNINGS[name] ?? name.replaceAll("_", " ")}: ${count}`;
}

function jobStatusTone(status: JobStatus): Tone {
  if (status === "running") return "accent";
  if (status === "queued") return "warning";
  if (status === "completed") return "success";
  if (status === "failed") return "danger";
  return "neutral";
}

function isStagedJob(job: JobSummary): job is AlignJobSummary | DenoiseJobSummary | PretrainJobSummary {
  return job.type === "align" || job.type === "denoise" || job.type === "pretrain";
}

function getJobTitle(job: JobSummary): string {
  if (job.type === "neuroglancer-convert") return "Neuroglancer";
  if (job.type === "align") return job.batchSize > 1 ? `Align · set ${job.batchIndex}/${job.batchSize}` : "Align";
  if (job.type === "denoise") return "Denoise";
  if (job.type === "pretrain") return "Pretrain";
  return "Save ROI";
}

function getJobDetails(job: JobSummary, doneText: string, pctValue: number): string[] {
  const common = [
    `Status: ${job.status}${job.current ? ` · ${job.current}` : ""}`,
    `Progress: ${doneText}${job.total > 0 ? ` (${pctValue}%)` : ""}`,
  ];

  if (job.type === "neuroglancer-convert") {
    return [
      ...common,
      `Dataset: ${job.displayName}`,
      `Output: ${job.outputDir}`,
      `TIFF copies: ${job.includeTiffs ? "included" : "not included"}`,
      ...job.layers.map(
        (layer) =>
          `${layer.kind} ${layer.name}: ${layer.source_dir}` +
          (layer.offset_xyz.some(Boolean) ? ` at X, Y, Z ${layer.offset_xyz.join(", ")}` : "") +
          (layer.color ? `, color ${layer.color}` : ""),
      ),
      ...job.boxes.map(
        (box) => `box ${box.name}: XYZ ${box.size_xyz.join(" x ")} at X, Y, Z ${box.offset_xyz.join(", ")}`,
      ),
    ];
  }

  if (job.type === "align") {
    const options = job.options;
    const off = [
      !options.deformations ? "deformation correction" : null,
      options.deformations && options.fine_fit === false ? "fine fit" : null,
      !options.multi_separation ? "multi-separation solve" : null,
      !options.band_correction ? "band correction" : null,
    ].filter(Boolean);
    const settings = Object.entries(options.settings);
    return [
      ...common,
      `XY pixels: ${options.xy_nm} nm` +
        (options.z_nm ? `, ${options.z_nm} nm Z step` : "") +
        (!options.even ? ", original slice positions" : ", evenly spaced"),
      `Saved as: ${
        options.output_bits === 8 || options.output_bits === 16 ? `${options.output_bits}-bit` : "input bit depth"
      }${options.compress ? ", compressed" : ""}`,
      `Align using: ${options.align_with}${off.length ? `; off: ${off.join(", ")}` : ""}${options.remove_lean ? "; lean removed" : ""}${options.keep_clipped ? "; clipped pixels kept" : ""}`,
      ...(settings.length
        ? [`Changed method settings: ${settings.map(([name, value]) => `${name}=${String(value)}`).join(", ")}`]
        : []),
      `GPUs: ${options.gpu_indices ? options.gpu_indices.join(", ") : "all"}`,
      ...job.pairs.flatMap((pair) => [
        `${pair.primary_dir}${pair.secondary_dir ? ` + ${pair.secondary_dir}` : ""}`,
        ...[pair.primary_output_dir, pair.secondary_output_dir].filter(Boolean).map((dir) => `→ ${dir}`),
        ...(pair.run_dir ? [`Record: ${pair.run_dir}`] : []),
      ]),
      ...job.logTail.slice(-10),
    ];
  }

  if (job.type === "pretrain") {
    const stages =
      job.base && job.deblur ? "base and deblur" : job.base ? "base" : `deblur on ${job.baseCheckpoint ?? "?"}`;
    const steps = [
      ...(job.base ? [`base ${job.settings.base_steps}`] : []),
      ...(job.deblur ? [`deblur ${job.settings.deblur_steps}`] : []),
    ];
    return [
      ...common,
      ...(job.resumed ? ["Resumed from the last saved steps"] : []),
      `Model folder: ${job.runDir}`,
      `Model: ${job.dimension.toUpperCase()}`,
      `Stages: ${stages}`,
      ...(job.deblur && job.sigmaMax ? [`Deblur sigma_max: ${formatAxes(job.sigmaMax)}`] : []),
      `Steps: ${steps.join(", ")}`,
      `Sets: ${job.trainingSets.length} training, ${job.validationSets.length} validation`,
      `GPUs: ${job.gpuIndices.join(", ")}`,
      `Model file: ${job.finalCheckpointPath}`,
      ...job.logTail.slice(-10),
    ];
  }

  if (job.type === "denoise") {
    return [
      ...common,
      `Model: ${job.modelName}${job.modelName.startsWith(job.dimension.toUpperCase()) ? "" : ` (${job.dimension.toUpperCase()})`}`,
      `Checkpoint: ${job.modelSource === "saved" ? "custom" : "pretrained"}`,
      `Routine: ${job.finetune ? "fine-tune and inference" : "inference only"}`,
      `Deblur: ${job.deblur && job.deblurStrength ? `strength ${formatAxes(job.deblurStrength)}` : "off"}`,
      `Saved as: ${job.outputBits}-bit${job.compress ? ", compressed" : ""}`,
      `GPUs: ${job.gpuIndices.join(", ")}`,
      `Shared run files: ${job.workDir}`,
      `Preprocessed dataset: ${job.datasetDeleted ? "deleted" : job.deleteDataset ? "deleted at the end" : "kept"}`,
      `Final checkpoint: ${job.finalCheckpointPath}`,
      ...(job.checkpointPath ? [`Selected checkpoint: ${job.checkpointPath}`] : []),
      ...job.pairs.map(
        (pair, index) =>
          `${index + 1}. ${pair.primary_dir}${
            pair.secondary_dir && pair.secondary_dir !== pair.primary_dir ? ` + ${pair.secondary_dir}` : ""
          } → ${pair.output_dir}`,
      ),
      ...job.logTail.slice(-10),
    ];
  }

  return [
    ...common,
    `ROI: x=${job.roi.x0 + 1}..${job.roi.x1}, y=${job.roi.y0 + 1}..${job.roi.y1}, z=${job.roi.z0 + 1}..${job.roi.z1}`,
    ...(job.addedPadding > 0 ? [`Padding: ${job.addedPadding}`] : []),
    `Mask cval: ${job.maskCval}`,
    ...(job.outputBits ? [`Saved as: ${job.outputBits}-bit`] : []),
    `Invert LUT: ${job.invertLut ? "yes" : "no"}`,
    ...job.datasets.map((dataset) => `${dataset.source_dir} → ${job.saveDir}/${dataset.save_to}`),
  ];
}

function formatBytes(value: number): string {
  const units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
  let amount = Math.max(0, value);
  let unit = 0;
  while (amount >= 1024 && unit < units.length - 1) {
    amount /= 1024;
    unit += 1;
  }
  return `${amount.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function estimateRemaining(status: string, elapsedMs: number, processed: number, total: number): string | null {
  if (status !== "running" || total <= 0 || processed < 5 || elapsedMs < 1500) return null;
  return `~${formatDurationMs(Math.max(0, Math.round((total - processed) * (elapsedMs / processed))))} left`;
}
