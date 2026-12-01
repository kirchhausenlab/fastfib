import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

const denoiseApi = vi.hoisted(() => ({
  defaults: vi.fn(),
  bundled: vi.fn(),
  validate: vi.fn(),
  start: vi.fn(),
  inspect: vi.fn(),
}));
const picker = vi.hoisted(() => ({ paths: [] as string[] }));

vi.mock("../api/denoise", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../api/denoise")>()),
  getDenoiseDefaults: denoiseApi.defaults,
  listBundledDenoiseModels: denoiseApi.bundled,
  validateDenoiseDatasets: denoiseApi.validate,
  startDenoiseJob: denoiseApi.start,
  inspectDenoiseCheckpoint: denoiseApi.inspect,
}));
vi.mock("../components/JobsProvider", () => ({
  useJobs: () => ({ jobs: [], loading: false, error: null, refresh: vi.fn() }),
}));
vi.mock("../components/ServerDirectoryPicker", () => ({
  default: ({ open, onSelect }: { open: boolean; onSelect: (path: string) => void }) =>
    open ? <button onClick={() => onSelect(picker.paths.shift() ?? "/data/SE")}>Select test directory</button> : null,
}));

import DenoisePage from "./DenoisePage";

const DEFAULTS = {
  baseFinetuneBatchSize: 8,
  baseFinetuneIterations: 5000,
  deblurFinetuneBatchSize: 4,
  deblurFinetuneIterations: 5000,
  inferenceBatchSize: 8,
  inferenceQuantiles: [0.0001, 0.9999] as [number, number],
};

const BUNDLED_MODELS = [
  {
    id: "3d-1nm-se-bse",
    dimension: "3d" as const,
    name: "1 nm",
    direction: "se-bse" as const,
    sigmaMax: [6, 6, 6],
    error: null,
  },
];

const VALID_VALIDATION = {
  valid: true,
  reasons: [],
  pairs: [
    {
      index: 0,
      valid: true,
      reasons: [],
      xyzShapeExpected: [16, 16, 8] as [number, number, number],
      primary: { path: "/data/SE", resolvedPath: "/data/SE", valid: true, reasons: [] },
      secondary: { path: "/data/BSE", resolvedPath: "/data/BSE", valid: true, reasons: [] },
      datasets: [],
    },
  ],
};

beforeEach(() => {
  vi.clearAllMocks();
  picker.paths = ["/data/SE", "/data/BSE"];
  denoiseApi.defaults.mockResolvedValue(DEFAULTS);
  denoiseApi.bundled.mockResolvedValue(BUNDLED_MODELS);
  denoiseApi.validate.mockResolvedValue(VALID_VALIDATION);
  denoiseApi.start.mockResolvedValue(undefined);
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({
      ok: true,
      json: async () => ({
        nvidiaSmiAvailable: true,
        gpus: [{ index: 0, name: "GPU", memoryUsedMiB: 0, memoryTotalMiB: 1 }],
      }),
    })),
  );
});

async function validateSet(user: ReturnType<typeof userEvent.setup>) {
  for (const button of screen.getAllByRole("button", { name: "Choose directory" })) {
    await user.click(button);
    await user.click(screen.getByRole("button", { name: "Select test directory" }));
  }
  await user.click(screen.getByRole("button", { name: "Validate" }));
  await screen.findByRole("button", { name: "Run" });
}

describe("DenoisePage", () => {
  it("retries failed mount-time defaults and bundled models fetches", async () => {
    const user = userEvent.setup();
    denoiseApi.defaults.mockRejectedValueOnce(new Error("Defaults failed")).mockResolvedValue(DEFAULTS);
    denoiseApi.bundled.mockRejectedValueOnce(new Error("Bundled models failed")).mockResolvedValue(BUNDLED_MODELS);

    render(<DenoisePage />);
    expect(await screen.findByText(/Defaults failed/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.queryByText(/Defaults failed/)).not.toBeInTheDocument());

    await validateSet(user);
    expect(await screen.findByText("Bundled models failed")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.queryByText("Bundled models failed")).not.toBeInTheDocument());
  });

  it("rejects non-whole-number batch/iteration inputs and clears queued message on edits", async () => {
    const user = userEvent.setup();
    render(<DenoisePage />);
    await validateSet(user);
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "GPU 0" })).toBeChecked());

    await user.click(screen.getByText("Advanced options"));
    const baseIterations = screen.getByLabelText("Base iterations");
    fireEvent.change(baseIterations, { target: { value: "1000.5" } });
    await user.click(screen.getByRole("button", { name: "Run" }));
    expect(await screen.findByText("Base iterations must be at least 1000.")).toBeInTheDocument();
    expect(denoiseApi.start).not.toHaveBeenCalled();

    fireEvent.change(baseIterations, { target: { value: "1e4" } });
    await user.click(screen.getByRole("button", { name: "Run" }));
    expect(await screen.findByText("Base iterations must be at least 1000.")).toBeInTheDocument();
    expect(denoiseApi.start).not.toHaveBeenCalled();

    fireEvent.change(baseIterations, { target: { value: "2000" } });
    await user.click(screen.getByRole("button", { name: "Run" }));
    expect(await screen.findByText("Denoise job queued.")).toBeInTheDocument();

    await user.click(screen.getByRole("checkbox", { name: "Compress" }));
    expect(screen.queryByText("Denoise job queued.")).not.toBeInTheDocument();
  });
});
