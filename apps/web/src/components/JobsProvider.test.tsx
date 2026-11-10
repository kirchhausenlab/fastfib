import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({ listJobs: vi.fn() }));
vi.mock("../api/jobs", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../api/jobs")>()),
  listJobs: api.listJobs,
}));

import JobsProvider, { useJobs } from "./JobsProvider";

function Probe() {
  const { jobs, error } = useJobs();
  return (
    <>
      <div data-testid="statuses">{jobs.map((job) => job.status).join(",")}</div>
      <div data-testid="error">{error ?? ""}</div>
    </>
  );
}

const running = { jobs: [{ jobId: "a", status: "running" }], nowMs: 0 };
const done = { jobs: [{ jobId: "a", status: "completed" }], nowMs: 0 };

beforeEach(() => {
  vi.useFakeTimers();
  api.listJobs.mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

it("keeps polling through a failed listing while jobs were active, showing the error until one succeeds", async () => {
  api.listJobs
    .mockResolvedValueOnce(running)
    .mockRejectedValueOnce(new Error("List jobs failed: 502 Bad Gateway"))
    .mockRejectedValueOnce(new Error("List jobs failed: 502 Bad Gateway"))
    .mockResolvedValueOnce(done);
  render(
    <JobsProvider>
      <Probe />
    </JobsProvider>,
  );
  await advance(0);
  expect(screen.getByTestId("statuses")).toHaveTextContent("running");

  await advance(1000);
  expect(api.listJobs).toHaveBeenCalledTimes(2);
  expect(screen.getByTestId("error")).toHaveTextContent("List jobs failed: 502 Bad Gateway");
  expect(screen.getByTestId("statuses")).toHaveTextContent("running");

  await advance(1000);
  expect(api.listJobs).toHaveBeenCalledTimes(3);
  expect(screen.getByTestId("error")).toHaveTextContent("List jobs failed: 502 Bad Gateway");

  await advance(1000);
  expect(api.listJobs).toHaveBeenCalledTimes(4);
  expect(screen.getByTestId("error")).toBeEmptyDOMElement();
  expect(screen.getByTestId("statuses")).toHaveTextContent("completed");

  // Nothing is active any more: polling stops.
  await advance(5000);
  expect(api.listJobs).toHaveBeenCalledTimes(4);
});

it("does not poll after a failed first listing", async () => {
  api.listJobs.mockRejectedValue(new Error("List jobs failed: 500"));
  render(
    <JobsProvider>
      <Probe />
    </JobsProvider>,
  );
  await advance(0);
  expect(screen.getByTestId("error")).toHaveTextContent("List jobs failed: 500");
  await advance(5000);
  expect(api.listJobs).toHaveBeenCalledTimes(1);
});
