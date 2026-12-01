import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

const preprocessApi = vi.hoisted(() => ({
  validate: vi.fn(),
  preview: vi.fn(),
  startBbox: vi.fn(),
  bboxStatus: vi.fn(),
  cancelBbox: vi.fn(),
}));
const jobsApi = vi.hoisted(() => ({ startRoiSave: vi.fn() }));
const picker = vi.hoisted(() => ({ paths: [] as string[] }));

vi.mock("../api/preprocess", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../api/preprocess")>()),
  validateDatasets: preprocessApi.validate,
  fetchPrimaryPreview: preprocessApi.preview,
  startBboxAnalysis: preprocessApi.startBbox,
  fetchBboxAnalysisStatus: preprocessApi.bboxStatus,
  cancelBboxAnalysis: preprocessApi.cancelBbox,
}));
vi.mock("../api/jobs", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../api/jobs")>()),
  startRoiSaveJob: jobsApi.startRoiSave,
}));
vi.mock("../components/JobsProvider", () => ({
  useJobs: () => ({ jobs: [], loading: false, error: null, refresh: vi.fn() }),
}));
vi.mock("../components/ServerDirectoryPicker", () => ({
  default: ({ open, onSelect }: { open: boolean; onSelect: (path: string) => void }) =>
    open ? <button onClick={() => onSelect(picker.paths.shift() ?? "/data/SE")}>Select test directory</button> : null,
}));

import PreprocessPage from "./PreprocessPage";

function makeValidation(dir: string, dtype = "uint8") {
  return {
    valid: true,
    reasons: [],
    tifCountExpected: 20,
    xyzShapeExpected: [100, 100, 20] as [number, number, number],
    datasets: [
      {
        path: dir,
        resolvedPath: dir,
        valid: true,
        reasons: [],
        tifCount: 20,
        shape2d: [100, 100] as [number, number],
        dtype,
        firstPixelValue: 0,
        preprocessCapabilities: {
          reducedPage: { status: "available" as const, pageIndex: 1, shape2d: [50, 50] as [number, number] },
          fibicsBbox: { available: false, cval: null, runs: null },
        },
      },
    ],
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  picker.paths = ["/data/SE"];
  preprocessApi.validate.mockResolvedValue(makeValidation("/data/SE"));
  preprocessApi.preview.mockResolvedValue({
    width: 4,
    height: 4,
    pixels: new Uint8Array(16),
    source: "reduced" as const,
    sourceBounds: { x0: 0, y0: 0, x1: 100, y1: 100 },
    z: 0,
  });
  preprocessApi.cancelBbox.mockResolvedValue(undefined);
  jobsApi.startRoiSave.mockResolvedValue(undefined);
});

async function openCropStep(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getAllByRole("button", { name: "Choose directory" })[0]);
  await user.click(screen.getByRole("button", { name: "Select test directory" }));
  await user.click(screen.getByRole("button", { name: "Validate" }));
  await user.click(await screen.findByRole("button", { name: "Start preprocessing" }));
}

describe("PreprocessPage", () => {
  it("resets saveTargets when returning to inputs and validating a different dataset", async () => {
    const user = userEvent.setup();
    picker.paths = ["/data/SE", "/data/InLens"];
    preprocessApi.validate
      .mockResolvedValueOnce(makeValidation("/data/SE"))
      .mockResolvedValueOnce(makeValidation("/data/InLens"));

    render(<PreprocessPage />);
    await openCropStep(user);
    expect(screen.getByRole("textbox", { name: "/data/SE output folder" })).toHaveValue("SE_");

    await user.click(screen.getByRole("button", { name: "Return" }));
    await openCropStep(user);
    expect(screen.getByRole("textbox", { name: "/data/InLens output folder" })).toHaveValue("InLens_");
  });

  it("cancels CommitNumberInput on Escape and reverts empty input instead of committing 0", async () => {
    const user = userEvent.setup();
    render(<PreprocessPage />);
    await openCropStep(user);

    const previewZ = screen.getByRole("spinbutton", { name: "Preview plane Z" });
    expect(previewZ).toHaveValue(1);

    // Commit a valid value first so we can verify Escape and empty revert to 5, not 1 or 0.
    await user.clear(previewZ);
    await user.type(previewZ, "5{Enter}");
    expect(previewZ).toHaveValue(5);

    // Escape must revert to 5 without committing 12.
    await user.clear(previewZ);
    await user.type(previewZ, "12{Escape}");
    expect(previewZ).toHaveValue(5);

    // Clearing to empty and blurring must revert to 5 without committing 0/1.
    await user.clear(previewZ);
    fireEvent.blur(previewZ);
    expect(previewZ).toHaveValue(5);
  });

  it("invalidates in-flight startBboxAnalysis and cancels stale jobId if maskCval changes", async () => {
    let resolveStart: (value: { jobId: string; total: number }) => void = () => undefined;
    preprocessApi.startBbox.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveStart = resolve;
        }),
    );

    const user = userEvent.setup();
    render(<PreprocessPage />);
    await openCropStep(user);

    await user.click(screen.getByRole("button", { name: "Run bounding box analysis" }));
    expect(preprocessApi.startBbox).toHaveBeenCalledTimes(1);

    // Change mask cval while startBboxAnalysis is still in-flight.
    const cvalInput = screen.getByRole("textbox", { name: "Mask cval" });
    await user.clear(cvalInput);
    await user.type(cvalInput, "255");

    // Stale start resolves after mask cval changed: must cancel stale jobId and never poll it.
    await act(async () => {
      resolveStart({ jobId: "stale-bbox-job", total: 20 });
    });

    await waitFor(() => expect(preprocessApi.cancelBbox).toHaveBeenCalledWith("stale-bbox-job"));
    expect(preprocessApi.bboxStatus).not.toHaveBeenCalled();
  });

  it("clears Loading preview overlay if Mask cval is cleared mid-fetch", async () => {
    preprocessApi.preview.mockImplementation(() => new Promise(() => undefined));

    const user = userEvent.setup();
    render(<PreprocessPage />);
    await openCropStep(user);

    expect(screen.getByText("Loading preview…")).toBeInTheDocument();

    const cvalInput = screen.getByRole("textbox", { name: "Mask cval" });
    await user.clear(cvalInput);
    expect(screen.queryByText("Loading preview…")).not.toBeInTheDocument();
  });

  it("rejects empty lower quantile on 16-bit to 8-bit conversion and clears queued message on edits", async () => {
    preprocessApi.validate.mockResolvedValue(makeValidation("/data/SE", "uint16"));
    const user = userEvent.setup();
    render(<PreprocessPage />);
    await openCropStep(user);
    await user.click(screen.getByRole("radio", { name: "Convert to 8-bit" }));

    const lower = screen.getByLabelText("Lower quantile");
    await user.clear(lower);
    await user.click(screen.getByRole("button", { name: "Save ROI" }));
    expect(await screen.findByText(/Lower and upper quantile must satisfy/)).toBeInTheDocument();
    expect(jobsApi.startRoiSave).not.toHaveBeenCalled();

    await user.type(lower, "0.0001");
    await user.click(screen.getByRole("button", { name: "Save ROI" }));
    expect(await screen.findByText("Save ROI job queued.")).toBeInTheDocument();

    await user.click(screen.getByRole("checkbox", { name: "Invert LUT" }));
    expect(screen.queryByText("Save ROI job queued.")).not.toBeInTheDocument();
  });
});
