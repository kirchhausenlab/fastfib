import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";

const jobs = vi.hoisted(() => ({
  value: {
    jobs: [] as unknown[],
    nowMs: Date.now(),
    loading: false,
    error: null as string | null,
    refresh: vi.fn(),
    stopJob: vi.fn(),
    removeJob: vi.fn(),
    resumeJob: vi.fn(),
    clearFinished: vi.fn(),
  },
}));
vi.mock("./JobsProvider", () => ({ useJobs: () => jobs.value }));

import ActivityPanel from "./ActivityPanel";

const now = Date.now();
const saveJob = (jobId: string, status: string) => ({
  jobId,
  type: "roi-save",
  status,
  createdAtMs: now,
  startedAtMs: status === "queued" ? null : now,
  finishedAtMs: status === "completed" ? now : null,
  processed: 1,
  total: 4,
  error: null,
  saveDir: "/data",
  datasets: [{ source_dir: "/data/InLens", save_to: "InLens_" }],
  roi: { x0: 0, x1: 8, y0: 0, y1: 8, z0: 0, z1: 4 },
  maskCval: "0",
  addedPadding: 0,
  outputBits: 8,
  windowQuantiles: [0.0001, 0.9999],
  conversions: null,
  interpolateScaleX: 1,
  interpolateScaleY: 1,
  invertLut: false,
  copyMetadataRisky: false,
  roundDownShapes: false,
  overwrite: false,
  current: null,
});

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify({ nvidiaSmiAvailable: false, gpus: [] }), { status: 200 })),
  );
  jobs.value.stopJob.mockReset();
  jobs.value.removeJob.mockReset();
  jobs.value.clearFinished.mockReset();
});

it("shows why stopping a job failed", async () => {
  jobs.value.jobs = [saveJob("job-1", "running")];
  jobs.value.stopJob.mockRejectedValue(new Error("Cancel job failed: 404 Not Found: Job not found."));
  render(<ActivityPanel onClose={vi.fn()} />);
  await userEvent.click(screen.getByRole("button", { name: "Stop" }));
  expect(jobs.value.stopJob).toHaveBeenCalledWith("job-1");
  expect(await screen.findByText("Cancel job failed: 404 Not Found: Job not found.")).toBeInTheDocument();
});

it("shows why removing a queued job or clearing finished jobs failed", async () => {
  jobs.value.jobs = [saveJob("job-1", "queued"), saveJob("job-2", "completed")];
  jobs.value.removeJob.mockRejectedValue(new Error("Remove job failed: 500 Internal Server Error"));
  jobs.value.clearFinished.mockRejectedValue(new Error("Clear jobs failed: 500 Internal Server Error"));
  render(<ActivityPanel onClose={vi.fn()} />);
  await userEvent.click(screen.getByRole("button", { name: "Remove" }));
  expect(await screen.findByText("Remove job failed: 500 Internal Server Error")).toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "Clear" }));
  expect(await screen.findByText("Clear jobs failed: 500 Internal Server Error")).toBeInTheDocument();
});
