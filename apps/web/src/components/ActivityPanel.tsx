import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { requestJson } from "../api/http";
import { Button, IconButton } from "../ui/Button";
import { Alert, Badge, EmptyState } from "../ui/Feedback";
import styles from "./ActivityPanel.module.css";
import { useGpuStatus } from "./GpuSelection";
import JobActivityItem from "./JobActivityItem";
import { useJobs } from "./JobsProvider";

type CpuStatus = {
  totalCores: number;
  activeCores: number;
  averageUtilizationPct: number;
  sampleWindowMs: number;
};

type ResourceState<T> = {
  loading: boolean;
  error: string | null;
  data: T | null;
  updatedAt: Date | null;
};

const EMPTY_RESOURCE = { loading: false, error: null, data: null, updatedAt: null };

export default function ActivityPanel({ onClose }: { onClose: () => void }) {
  const jobs = useJobs();
  const didAutoRefresh = useRef(false);
  const [cpu, setCpu] = useState<ResourceState<CpuStatus>>(EMPTY_RESOURCE);
  const { status: gpus, refresh: refreshGpus } = useGpuStatus();
  const [clearState, setClearState] = useState<{ busy: boolean; error: string | null }>({ busy: false, error: null });
  const serverHostname = getServerHostnameFromDom();

  const refreshCpu = useCallback(async () => {
    setCpu((current) => ({ ...current, loading: true, error: null }));
    try {
      const data = await requestJson<CpuStatus>("/api/status/cpu", "CPU status failed");
      setCpu({ loading: false, error: null, data, updatedAt: new Date() });
    } catch (error) {
      setCpu((current) => ({
        ...current,
        loading: false,
        error: error instanceof Error ? error.message : "Unknown error",
      }));
    }
  }, []);

  const clearFinished = async () => {
    setClearState({ busy: true, error: null });
    try {
      await jobs.clearFinished();
      setClearState({ busy: false, error: null });
    } catch (error) {
      setClearState({ busy: false, error: error instanceof Error ? error.message : "Unknown error" });
    }
  };

  useEffect(() => {
    if (didAutoRefresh.current) return;
    didAutoRefresh.current = true;
    void refreshCpu();
    void refreshGpus();
  }, [refreshCpu, refreshGpus]);

  const queuePositions = useMemo(() => {
    const queued = jobs.jobs
      .filter((job) => job.status === "queued")
      .sort((left, right) => left.createdAtMs - right.createdAtMs || left.jobId.localeCompare(right.jobId));
    return new Map(queued.map((job, index) => [job.jobId, index + 1]));
  }, [jobs.jobs]);

  const hasFinished = jobs.jobs.some((job) => job.status !== "running" && job.status !== "queued");

  return (
    <aside className={styles.panel} aria-label="Activity">
      <header className={styles.header}>
        <h2 className={styles.title}>Activity</h2>
        <IconButton label="Close activity" size="compact" variant="quiet" onClick={onClose}>
          <svg className={styles.closeGlyph} viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <path d="M3 3l10 10M13 3 3 13" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
        </IconButton>
      </header>

      <div className={styles.scroll}>
        <section className={styles.section} aria-labelledby="activity-jobs-title">
          <div className={styles.sectionHeader}>
            <h3 id="activity-jobs-title" className={styles.sectionTitle}>
              Jobs
            </h3>
            <div className={styles.sectionActions}>
              <Button size="compact" variant="quiet" busy={jobs.loading} onClick={() => void jobs.refresh()}>
                Refresh
              </Button>
              <Button
                size="compact"
                variant="quiet"
                busy={clearState.busy}
                disabled={!hasFinished}
                onClick={() => void clearFinished()}
              >
                Clear
              </Button>
            </div>
          </div>
          {jobs.error ? (
            <Alert tone="danger" role="alert">
              {jobs.error}
            </Alert>
          ) : null}
          {clearState.error ? (
            <Alert tone="danger" role="alert">
              {clearState.error}
            </Alert>
          ) : null}
          {jobs.jobs.length === 0 ? <EmptyState>No jobs</EmptyState> : null}
          {jobs.jobs.length > 0 ? (
            <div className={styles.jobList}>
              {jobs.jobs.map((job) => (
                <JobActivityItem
                  key={job.jobId}
                  job={job}
                  nowMs={jobs.nowMs}
                  queuePosition={queuePositions.get(job.jobId) ?? null}
                  onStop={() => jobs.stopJob(job.jobId)}
                  onRemove={() => jobs.removeJob(job.jobId)}
                  onResume={() => jobs.resumeJob(job.jobId)}
                />
              ))}
            </div>
          ) : null}
        </section>

        <details className={styles.system}>
          <summary className={styles.systemSummary}>
            <span className={styles.systemTitle}>System</span>
            <Badge>{serverHostname ?? "Unknown server"}</Badge>
          </summary>
          <div className={styles.systemBody}>
            <div className={styles.systemGroup}>
              <div className={styles.systemHeader}>
                <span>CPU</span>
                <Button size="compact" variant="quiet" busy={cpu.loading} onClick={() => void refreshCpu()}>
                  Refresh
                </Button>
              </div>
              {cpu.error ? (
                <Alert tone="danger" role="alert">
                  {cpu.error}
                </Alert>
              ) : null}
              {cpu.data ? (
                <>
                  <Metric label="Active cores" value={`${cpu.data.activeCores}/${cpu.data.totalCores}`} />
                  <Metric label="Utilization" value={`${cpu.data.averageUtilizationPct}%`} />
                  {cpu.updatedAt ? <div className={styles.updated}>Updated {formatTime(cpu.updatedAt)}</div> : null}
                </>
              ) : null}
            </div>

            <div className={styles.systemGroup}>
              <div className={styles.systemHeader}>
                <span>GPU</span>
                <Button size="compact" variant="quiet" busy={gpus.loading} onClick={() => void refreshGpus()}>
                  Refresh
                </Button>
              </div>
              {gpus.error ? (
                <Alert tone="danger" role="alert">
                  {gpus.error}
                </Alert>
              ) : null}
              {gpus.data?.error ? (
                <Alert tone="danger" role="alert">
                  {gpus.data.error}
                </Alert>
              ) : null}
              {gpus.data?.gpus.map((gpu) => (
                <Metric
                  key={gpu.index}
                  label={`GPU ${gpu.index}`}
                  value={`${gpu.memoryUsedMiB}/${gpu.memoryTotalMiB} MiB · ${pct(gpu.memoryUsedMiB, gpu.memoryTotalMiB)}%`}
                />
              ))}
              {gpus.data && gpus.data.gpus.length === 0 ? (
                <Metric label="NVIDIA" value={gpus.data.nvidiaSmiAvailable ? "No GPUs" : "Unavailable"} />
              ) : null}
              {gpus.updatedAt ? <div className={styles.updated}>Updated {formatTime(gpus.updatedAt)}</div> : null}
            </div>
          </div>
        </details>
      </div>
    </aside>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className={styles.metric}>
      <span>{label}</span>
      <span className={styles.metricValue}>{value}</span>
    </div>
  );
}

function getServerHostnameFromDom(): string | null {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="fastfib-server-hostname"]');
  const value = meta?.content?.trim();
  return value && value !== "__FASTFIB_SERVER_HOSTNAME__" ? value : null;
}

function formatTime(date: Date): string {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function pct(used: number, total: number): number {
  return total > 0 ? Math.round((used / total) * 100) : 0;
}
