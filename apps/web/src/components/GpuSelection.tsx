import { useCallback, useState } from "react";

import { requestJson } from "../api/http";
import workflowStyles from "../patterns/Workflow.module.css";
import { Button } from "../ui/Button";
import { Checkbox, Field, TextInput } from "../ui/Controls";
import { Alert } from "../ui/Feedback";

type GpuInfo = {
  index: number;
  name: string;
  memoryUsedMiB: number;
  memoryTotalMiB: number;
};

type GpuStatus = {
  nvidiaSmiAvailable: boolean;
  gpus: GpuInfo[];
  error?: string;
};

/** The GPU indices typed as "0,1" (commas or spaces), or why they cannot be used. */
export function parseGpuInput(value: string): number[] | string {
  const parts = value
    .split(/[,\s]+/)
    .map((part) => part.trim())
    .filter(Boolean);
  if (parts.length === 0) return "Choose at least one GPU.";
  const bad = parts.filter((part) => !/^\d+$/.test(part));
  if (bad.length > 0) {
    return `GPU indices must be whole numbers of 0 or more, separated by commas: ${bad.map((part) => JSON.stringify(part)).join(", ")}.`;
  }
  return [...new Set(parts.map((part) => Number.parseInt(part, 10)))];
}

type GpuStatusState = { loading: boolean; error: string | null; data: GpuStatus | null; updatedAt: Date | null };

/** The server's GPUs; ``refresh`` reloads them and returns the new status (null on failure). */
export function useGpuStatus() {
  const [status, setStatus] = useState<GpuStatusState>({ loading: false, error: null, data: null, updatedAt: null });
  const refresh = useCallback(async (): Promise<GpuStatus | null> => {
    setStatus((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const data = await requestJson<GpuStatus>("/api/status/gpus", "GPU status failed");
      setStatus({ loading: false, error: null, data, updatedAt: new Date() });
      return data;
    } catch (error) {
      setStatus((prev) => ({
        ...prev,
        loading: false,
        error: error instanceof Error ? error.message : "Unknown error",
      }));
      return null;
    }
  }, []);
  return { status, refresh };
}

/**
 * The GPUs chosen for a job, as typed ("0,1"). ``refresh`` reloads the server's GPUs and, while nothing
 * is chosen, chooses every one of them.
 */
export function useGpuInput() {
  const { status, refresh: loadGpus } = useGpuStatus();
  const [value, setValue] = useState("");
  const refresh = useCallback(async () => {
    const data = await loadGpus();
    if (data && data.gpus.length > 0)
      setValue((prev) => (prev.trim() ? prev : data.gpus.map((gpu) => gpu.index).join(",")));
  }, [loadGpus]);
  return { status, value, setValue, refresh };
}

/** One checkbox per GPU the server reports, or an index list when it reports none. */
export default function GpuSelection({
  status,
  value,
  onChange,
  onRetry,
  disabled,
  jobLabel,
  label = "GPU selection",
}: {
  status: GpuStatusState;
  value: string;
  onChange: (value: string) => void;
  /** Ask the server for its GPUs again, offered when that failed. */
  onRetry: () => void;
  disabled?: boolean;
  /** Names the job in the explanations, such as "denoise job". */
  jobLabel: string;
  label?: string;
}) {
  const parsed = parseGpuInput(value);
  const indices = typeof parsed === "string" ? [] : parsed;
  return (
    <>
      <div className={workflowStyles.settingRow} aria-label={label}>
        <div className={workflowStyles.subheading}>GPUs</div>
        {status.data?.gpus.length ? (
          status.data.gpus.map((gpu) => (
            <Checkbox
              key={gpu.index}
              label={`GPU ${gpu.index}`}
              explanation={`Use GPU ${gpu.index} for this ${jobLabel}.`}
              checked={indices.includes(gpu.index)}
              disabled={disabled}
              onChange={(event) => {
                const next = new Set(indices);
                if (event.target.checked) next.add(gpu.index);
                else next.delete(gpu.index);
                onChange([...next].sort((a, b) => a - b).join(","));
              }}
            />
          ))
        ) : (
          <Field
            label="Indices"
            explanation="Comma-separated GPU numbers to use, such as 0,1."
            error={value.trim() && typeof parsed === "string" ? parsed : undefined}
          >
            <TextInput value={value} disabled={disabled} onChange={(event) => onChange(event.target.value)} />
          </Field>
        )}
      </div>
      {status.error || status.data?.error ? (
        <Alert tone="danger" role="alert">
          <div className={workflowStyles.alertWithAction}>
            <span>{status.error ?? status.data?.error}</span>
            <Button variant="secondary" size="compact" busy={status.loading} disabled={disabled} onClick={onRetry}>
              Retry
            </Button>
          </div>
        </Alert>
      ) : null}
    </>
  );
}
