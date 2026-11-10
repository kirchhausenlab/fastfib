import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";

import type { JobSummary } from "../api/jobs";
import { cancelJob, clearFinishedJobs, listJobs, removeJob } from "../api/jobs";
import { resumePretrainJob } from "../api/pretrain";

type JobsContextValue = {
  jobs: JobSummary[];
  /** The server's clock at the last listing; job times are measured against it. */
  nowMs: number;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  stopJob: (jobId: string) => Promise<void>;
  removeJob: (jobId: string) => Promise<void>;
  /** Continue a stopped or failed Pretrain job. */
  resumeJob: (jobId: string) => Promise<void>;
  clearFinished: () => Promise<void>;
};

const JobsContext = createContext<JobsContextValue | null>(null);

export function useJobs(): JobsContextValue {
  const ctx = useContext(JobsContext);
  if (!ctx) throw new Error("useJobs must be used within <JobsProvider>.");
  return ctx;
}

export default function JobsProvider({ children }: { children: ReactNode }) {
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [nowMs, setNowMs] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  // Whether the last listing had running or queued jobs: polling goes on while it did, through failures.
  const hasActiveRef = useRef(false);
  const refreshRef = useRef<() => Promise<void>>(async () => undefined);

  const refresh = useCallback(async () => {
    abortRef.current?.abort();
    if (pollTimerRef.current) window.clearTimeout(pollTimerRef.current);
    pollTimerRef.current = null;
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    try {
      const data = await listJobs({ signal: controller.signal });
      setJobs(data.jobs);
      setNowMs(data.nowMs);
      setError(null);
      hasActiveRef.current = data.jobs.some((job) => job.status === "running" || job.status === "queued");
    } catch (err) {
      if (controller.signal.aborted) return;
      // The error stays shown until a listing succeeds.
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false);
        if (hasActiveRef.current) pollTimerRef.current = window.setTimeout(() => void refreshRef.current(), 1000);
      }
    }
  }, []);
  refreshRef.current = refresh;

  useEffect(() => {
    void refresh();
    return () => {
      abortRef.current?.abort();
      if (pollTimerRef.current) window.clearTimeout(pollTimerRef.current);
    };
  }, [refresh]);

  const stopJob = useCallback(
    async (jobId: string) => {
      await cancelJob(jobId);
      void refresh();
    },
    [refresh],
  );

  const removeJobById = useCallback(
    async (jobId: string) => {
      await removeJob(jobId);
      void refresh();
    },
    [refresh],
  );

  const resumeJob = useCallback(
    async (jobId: string) => {
      await resumePretrainJob(jobId);
      void refresh();
    },
    [refresh],
  );

  const clearFinished = useCallback(async () => {
    await clearFinishedJobs();
    void refresh();
  }, [refresh]);

  const value = useMemo(
    () => ({ jobs, nowMs, loading, error, refresh, stopJob, removeJob: removeJobById, resumeJob, clearFinished }),
    [clearFinished, error, jobs, loading, nowMs, refresh, removeJobById, resumeJob, stopJob],
  );

  return <JobsContext.Provider value={value}>{children}</JobsContext.Provider>;
}
