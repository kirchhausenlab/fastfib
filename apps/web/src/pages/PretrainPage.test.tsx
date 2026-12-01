import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

const denoiseApi = vi.hoisted(() => ({ validate: vi.fn(), inspect: vi.fn() }));
const pretrainApi = vi.hoisted(() => ({ defaults: vi.fn(), start: vi.fn() }));
const picker = vi.hoisted(() => ({ paths: [] as string[] }));

vi.mock("../api/denoise", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../api/denoise")>()),
  validateDenoiseDatasets: denoiseApi.validate,
  inspectDenoiseCheckpoint: denoiseApi.inspect,
}));
vi.mock("../api/pretrain", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../api/pretrain")>()),
  getPretrainDefaults: pretrainApi.defaults,
  startPretrainJob: pretrainApi.start,
}));
vi.mock("../components/JobsProvider", () => ({
  useJobs: () => ({ jobs: [], loading: false, error: null, refresh: vi.fn() }),
}));
vi.mock("../components/ServerDirectoryPicker", () => ({
  default: ({ open, onSelect }: { open: boolean; onSelect: (path: string) => void }) =>
    open ? (
      <button onClick={() => onSelect(picker.paths.shift() ?? "/data/primary")}>Select test directory</button>
    ) : null,
}));

import PretrainPage from "./PretrainPage";

const RECIPE_3D = {
  base_steps: 100000,
  deblur_steps: 100000,
  learning_rate: 0.0001,
  warmup_steps: 1000,
  base_batch_size: 8,
  deblur_batch_size: 4,
  patch_shape: [128, 128, 128] as [number, number, number],
  patch_overlap: [32, 32, 32] as [number, number, number],
  save_interval: 1000,
  chs_hidden: 32,
  depth: 3,
  kernel_size: 3,
  lambda_anchor: 0,
  lambda_zero_consistency: 0.5,
  sigma_ramp_steps: 5000,
  compile: true,
  mixed_precision: true,
};

const VALID_VALIDATION = {
  valid: true,
  reasons: [],
  pairs: [
    {
      index: 0,
      valid: true,
      reasons: [],
      primary: { path: "/data/se", resolvedPath: "/data/se", valid: true, reasons: [] },
      secondary: { path: "/data/bse", resolvedPath: "/data/bse", valid: true, reasons: [] },
      datasets: [],
    },
  ],
};

beforeEach(() => {
  vi.clearAllMocks();
  picker.paths = ["/data/se", "/data/bse"];
  pretrainApi.defaults.mockResolvedValue(RECIPE_3D);
  pretrainApi.start.mockResolvedValue(undefined);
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

async function chooseAndValidate(user: ReturnType<typeof userEvent.setup>) {
  for (const button of screen.getAllByRole("button", { name: "Choose directory" })) {
    await user.click(button);
    await user.click(screen.getByRole("button", { name: "Select test directory" }));
  }
  await user.click(screen.getByRole("button", { name: "Validate" }));
}

describe("PretrainPage", () => {
  it("shows failed validation expanded with failure reasons visible", async () => {
    const user = userEvent.setup();
    denoiseApi.validate.mockResolvedValue({
      valid: false,
      reasons: ["Detector stacks do not match."],
      pairs: [
        {
          index: 0,
          valid: false,
          reasons: ["Slice counts differ."],
          primary: { path: "/data/se", resolvedPath: "/data/se", valid: true, reasons: [] },
          secondary: { path: "/data/bse", resolvedPath: "/data/bse", valid: false, reasons: ["Missing TIFFs"] },
          datasets: [],
        },
      ],
    });

    render(<PretrainPage />);
    await chooseAndValidate(user);

    expect(await screen.findByText("Detector stacks do not match.")).toBeVisible();
    expect(screen.getByText("Slice counts differ.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Collapse" })).toBeInTheDocument();
  });

  it("clears stale 3D recipe and surfaces 2D defaultsError when switching to 2D fails", async () => {
    const user = userEvent.setup();
    denoiseApi.validate.mockResolvedValue(VALID_VALIDATION);
    pretrainApi.defaults.mockImplementation(async (dim: "2d" | "3d") => {
      if (dim === "2d") throw new Error("2D recipe unavailable");
      return RECIPE_3D;
    });

    render(<PretrainPage />);
    await chooseAndValidate(user);
    await screen.findByRole("button", { name: "Run" });

    await user.click(screen.getByRole("radio", { name: "2D" }));
    await waitFor(() => expect(pretrainApi.defaults).toHaveBeenCalledWith("2d", expect.anything()));

    await user.click(screen.getByRole("button", { name: "Run" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("2D recipe unavailable");
    expect(pretrainApi.start).not.toHaveBeenCalled();
  });

  it("clears queued confirmation banner on subsequent edits", async () => {
    const user = userEvent.setup();
    denoiseApi.validate.mockResolvedValue(VALID_VALIDATION);

    render(<PretrainPage />);
    await chooseAndValidate(user);
    await screen.findByRole("button", { name: "Run" });

    for (const axis of ["Z", "Y", "X"]) {
      await user.type(screen.getByLabelText(`Deblur sigma_max ${axis} (px)`), "2");
    }
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "GPU 0" })).toBeChecked());

    await user.click(screen.getByRole("button", { name: "Run" }));
    expect(await screen.findByText("Pretrain job queued.")).toBeInTheDocument();

    await user.click(screen.getByRole("checkbox", { name: "Deblur" }));
    expect(screen.queryByText("Pretrain job queued.")).not.toBeInTheDocument();
  });
});
