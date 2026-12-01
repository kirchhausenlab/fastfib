/** State shared by the workflow pages: detector sets, validation, the save directory and queued submission. */
import { useCallback, useEffect, useRef, useState } from "react";

import { ConflictsError } from "../api/http";
import { useJobs } from "../components/JobsProvider";
import { commonParentPath } from "../lib/paths";
import type { DetectorRole, DetectorSet } from "./DatasetSelection";

/**
 * An editable list of detector sets with ids ``<prefix>-<n>``. ``onChange`` runs after every edit
 * (the pages drop their validation then); a set is removed only while more than ``minSets`` remain.
 */
export function useDetectorSets(prefix: string, initialCount: number, onChange: () => void, minSets = 1) {
  const nextIdRef = useRef(initialCount + 1);
  const [sets, setSets] = useState<DetectorSet[]>(() =>
    Array.from({ length: initialCount }, (_, idx) => ({
      id: `${prefix}-${idx + 1}`,
      primaryPath: null,
      secondaryPath: null,
    })),
  );
  const setPath = (setId: string, role: DetectorRole, path: string) => {
    setSets((prev) =>
      prev.map((set) =>
        set.id === setId ? { ...set, [role === "primary" ? "primaryPath" : "secondaryPath"]: path } : set,
      ),
    );
    onChange();
  };
  const add = () => {
    const id = `${prefix}-${nextIdRef.current}`;
    nextIdRef.current += 1;
    setSets((prev) => [...prev, { id, primaryPath: null, secondaryPath: null }]);
    onChange();
  };
  const clear = (setId: string) => {
    setSets((prev) => prev.map((set) => (set.id === setId ? { ...set, primaryPath: null, secondaryPath: null } : set)));
    onChange();
  };
  const remove = (setId: string) => {
    setSets((prev) => (prev.length > minSets ? prev.filter((set) => set.id !== setId) : prev));
    onChange();
  };
  return { sets, setPath, add, clear, remove };
}

type ValidationState<T> = { loading: boolean; error: string | null; data: T | null };

const NO_VALIDATION = { loading: false, error: null, data: null };

/**
 * A validation request and its result. A new ``run`` or a ``reset`` aborts the request in flight, whose
 * answer is then ignored.
 */
export function useValidation<T>() {
  const abortRef = useRef<AbortController | null>(null);
  const [validation, setValidation] = useState<ValidationState<T>>(NO_VALIDATION);
  /**
   * Validate with ``load``. ``onResult`` sees the result just before it is shown (state set there renders
   * with it); a failed or superseded request shows nothing new.
   */
  const run = useCallback(async (load: (signal: AbortSignal) => Promise<T>, onResult?: (data: T) => void) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setValidation((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const data = await load(controller.signal);
      if (controller.signal.aborted) return;
      onResult?.(data);
      setValidation({ loading: false, error: null, data });
    } catch (error) {
      if (controller.signal.aborted) return;
      setValidation({ loading: false, error: error instanceof Error ? error.message : "Unknown error", data: null });
    }
  }, []);
  /** Show why validation cannot start, without asking the server. */
  const fail = useCallback((error: string) => {
    abortRef.current?.abort();
    setValidation({ loading: false, error, data: null });
  }, []);
  const reset = useCallback(() => {
    abortRef.current?.abort();
    setValidation(NO_VALIDATION);
  }, []);
  return { validation, run, fail, reset };
}

/**
 * The save directory: the validated input folders' shared parent unless one was chosen by hand for
 * this validation (a new validation result drops the choice).
 */
export function useSaveDirectory(validation: unknown, inputPaths: string[] | null) {
  const [chosen, setChosen] = useState<string | null>(null);
  useEffect(() => {
    setChosen(null);
  }, [validation]);
  const defaultDir = inputPaths ? commonParentPath(inputPaths) : null;
  return { saveDir: chosen ?? defaultDir ?? "", setSaveDir: setChosen };
}

/**
 * Submission of a job to the queue. ``submit`` starts it with ``start``; when the server lists outputs
 * that already exist, ``conflicts`` holds them until ``confirmOverwrite`` resubmits the same payload with
 * ``overwrite: true`` or ``cancelOverwrite`` drops it. Other failures go to ``error``. A queued job sets
 * ``message`` to ``queuedMessage`` of what ``start`` returned; ``setError`` (which the pages call on every
 * edit) clears it.
 */
export function useQueuedSubmit<P extends { overwrite: boolean }, C, R = void>(
  start: (payload: P) => Promise<R>,
  queuedMessage: (result: R) => string,
) {
  const jobs = useJobs();
  const jobsRef = useRef(jobs);
  jobsRef.current = jobs;
  const startRef = useRef(start);
  startRef.current = start;
  const queuedMessageRef = useRef(queuedMessage);
  queuedMessageRef.current = queuedMessage;
  const pendingRef = useRef<P | null>(null);
  const busyRef = useRef(false);
  const [busy, setBusy] = useState(false);
  const [error, setErrorState] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [conflicts, setConflicts] = useState<C[] | null>(null);
  const setError = useCallback((next: string | null) => {
    setErrorState(next);
    setMessage(null);
  }, []);

  const submit = useCallback(
    async (payload: P) => {
      pendingRef.current = payload;
      setError(null);
      busyRef.current = true;
      setBusy(true);
      try {
        const result = await startRef.current(payload);
        setConflicts(null);
        setMessage(queuedMessageRef.current(result));
        void jobsRef.current.refresh();
      } catch (failure) {
        if (failure instanceof ConflictsError) {
          setConflicts(failure.conflicts as C[]);
        } else {
          setConflicts(null);
          setErrorState(failure instanceof Error ? failure.message : "Unknown error");
        }
      } finally {
        busyRef.current = false;
        setBusy(false);
      }
    },
    [setError],
  );
  const confirmOverwrite = useCallback(() => {
    const pending = pendingRef.current;
    if (pending) void submit({ ...pending, overwrite: true });
  }, [submit]);
  const cancelOverwrite = useCallback(() => {
    if (!busyRef.current) setConflicts(null);
  }, []);
  return { busy, error, setError, message, conflicts, submit, confirmOverwrite, cancelOverwrite };
}
