import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({ validate: vi.fn(), start: vi.fn(), settings: vi.fn() }));
vi.mock("../api/align", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../api/align")>()),
  validateAlignDatasets: api.validate,
  startAlignJob: api.start,
  fetchAlignSettings: api.settings,
}));
vi.mock("../components/JobsProvider", () => ({ useJobs: () => ({ refresh: vi.fn() }) }));
const picker = vi.hoisted(() => ({ selection: "/data/primary" }));
vi.mock("../components/ServerDirectoryPicker", () => ({
  default: ({ open, onSelect }: { open: boolean; onSelect: (path: string) => void }) =>
    open ? <button onClick={() => onSelect(picker.selection)}>Select test directory</button> : null,
}));

import AlignPage from "./AlignPage";
import { savedBitChoices } from "./align/AlignSettings";

const SETTINGS = [
  { name: "acceptance_reduction", kind: "float", default: 0.1, description: "Minimum error reduction." },
  { name: "separations", kind: "ints", default: [2, 4, 8, 16], description: "Separations." },
];

function pairOf(primary: string, secondary: string | null) {
  return {
    index: 0,
    valid: true,
    reasons: [],
    primary: { path: primary },
    secondary: secondary ? { path: secondary } : null,
  };
}

async function validate(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getAllByRole("button", { name: "Choose directory" })[0]);
  await user.click(screen.getByRole("button", { name: "Select test directory" }));
  await user.click(screen.getByRole("button", { name: "Validate" }));
}

beforeEach(() => {
  api.start.mockReset();
  api.settings.mockResolvedValue(SETTINGS);
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({
      ok: true,
      json: async () => ({
        nvidiaSmiAvailable: true,
        gpus: [0, 1].map((index) => ({ index, name: "GPU", memoryUsedMiB: 0, memoryTotalMiB: 1 })),
      }),
    })),
  );
});

it("queues the alignment with one detector and the default settings", async () => {
  const user = userEvent.setup();
  api.validate.mockResolvedValue({ valid: true, reasons: [], pairs: [pairOf("/data/InLens", null)] });
  api.start.mockResolvedValue(["align-1"]);
  picker.selection = "/data/InLens";
  render(<AlignPage />);
  await validate(user);
  await screen.findByRole("button", { name: "Align" });
  expect(api.validate).toHaveBeenCalledWith(
    [{ primaryDir: "/data/InLens", secondaryDir: undefined }],
    expect.anything(),
  );
  expect(screen.queryByLabelText("Algorithm")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("Align using")).not.toBeInTheDocument();
  await waitFor(() => expect(screen.getByRole("checkbox", { name: "GPU 1" })).toBeChecked());
  await user.click(screen.getByRole("button", { name: "Align" }));
  await waitFor(() =>
    expect(api.start).toHaveBeenCalledWith({
      saveDir: "/data",
      pairs: [
        {
          primaryDir: "/data/InLens",
          secondaryDir: undefined,
          primaryOutputName: "InLens_aligned",
          secondaryOutputName: undefined,
        },
      ],
      options: {
        xyNm: 1,
        zNm: null,
        deformations: true,
        fineFit: true,
        bandCorrection: true,
        even: true,
        compress: false,
        outputBits: "keep",
        windowQuantiles: [0.0001, 0.9999],
        alignWith: "both",
        multiSeparation: true,
        removeLean: false,
        keepClipped: false,
        gpuIndices: [0, 1],
        settings: {},
      },
      overwrite: false,
    }),
  );
});

it("sends the chosen detectors, steps, outputs and changed method settings", async () => {
  const user = userEvent.setup();
  api.validate.mockResolvedValue({ valid: true, reasons: [], pairs: [pairOf("/data/InLens", "/data/ESB")] });
  api.start.mockResolvedValue(["align-1"]);
  picker.selection = "/data/InLens";
  render(<AlignPage />);
  await validate(user);
  await screen.findByRole("button", { name: "Align" });
  await user.selectOptions(screen.getByLabelText("Align using"), "primary");
  const xy = screen.getByLabelText("XY pixel size (nm)");
  await user.clear(xy);
  await user.type(xy, "5");
  await user.type(screen.getByLabelText("Z step (nm)"), "4.5");
  // Off on XY turns off the whole correction within slices, fine fit and band correction included.
  await user.click(screen.getByRole("checkbox", { name: "On XY" }));
  expect(screen.getByRole("checkbox", { name: "Band correction" })).toBeDisabled();
  expect(screen.getByRole("checkbox", { name: "Fine fit" })).toBeDisabled();
  await user.click(screen.getByRole("checkbox", { name: "On XY" }));
  await user.click(screen.getByRole("checkbox", { name: "Remove slow drift" }));
  await user.click(screen.getByRole("checkbox", { name: "Compress" }));
  // 8-bit data: remain by default; 16-bit output and the note on Denoise on request.
  expect(screen.getByText("Your data is 8-bit.")).toBeInTheDocument();
  expect(screen.queryByText("Denoise accepts 8-bit data only.")).not.toBeInTheDocument();
  await user.click(screen.getByRole("radio", { name: "Convert to 16-bit" }));
  expect(screen.getByText("Denoise accepts 8-bit data only.")).toBeInTheDocument();
  expect(screen.queryByLabelText("Lower quantile")).not.toBeInTheDocument();
  // Every detector is saved: no checkbox to leave one out.
  expect(screen.queryByRole("checkbox", { name: /^Save / })).not.toBeInTheDocument();
  await waitFor(() => expect(screen.getByRole("checkbox", { name: "GPU 0" })).toBeChecked());
  await user.click(screen.getByRole("checkbox", { name: "GPU 0" }));
  const separations = await screen.findByLabelText("Separations");
  await user.clear(separations);
  await user.type(separations, "2, 4");
  expect(screen.getByText(/1 method setting differs from the validated values/)).toBeInTheDocument();
  const restore = screen.getByRole("button", { name: "Restore defaults" });
  await user.click(restore);
  expect(screen.getByLabelText("Separations")).not.toHaveValue("2, 4");
  expect(screen.queryByText(/method setting differs/)).not.toBeInTheDocument();
  expect(restore).toBeDisabled();
  await user.click(screen.getByRole("checkbox", { name: "Keep clipped pixels" }));
  expect(restore).toBeEnabled();
  await user.click(screen.getByRole("checkbox", { name: "Band correction" }));
  await user.clear(screen.getByLabelText("Separations"));
  await user.type(screen.getByLabelText("Separations"), "2, 4");
  await user.click(screen.getByRole("button", { name: "Align" }));
  await waitFor(() =>
    expect(api.start).toHaveBeenCalledWith(
      expect.objectContaining({
        pairs: [
          {
            primaryDir: "/data/InLens",
            secondaryDir: "/data/ESB",
            primaryOutputName: "InLens_aligned",
            secondaryOutputName: "ESB_aligned",
          },
        ],
        options: expect.objectContaining({
          xyNm: 5,
          zNm: 4.5,
          fineFit: false,
          alignWith: "primary",
          deformations: true,
          multiSeparation: true,
          bandCorrection: false,
          even: true,
          removeLean: true,
          keepClipped: true,
          compress: true,
          outputBits: 16,
          gpuIndices: [1],
          settings: { separations: [2, 4] },
        }),
      }),
    ),
  );
});

it("defaults the save directory to the inputs' parent and forgets a chosen one on revalidation", async () => {
  const user = userEvent.setup();
  picker.selection = "/data/run/InLens";
  api.validate.mockResolvedValue({
    valid: true,
    reasons: [],
    pairs: [pairOf("/data/run/InLens", "/data/run/ESB")],
  });
  api.start.mockResolvedValue(["align-a"]);
  render(<AlignPage />);
  await validate(user);
  await screen.findByRole("button", { name: "Align" });
  const saveDirectory = () => screen.getByRole("button", { name: "Choose save directory" }).closest("div")!;
  expect(within(saveDirectory()).getByText("/data/run")).toBeInTheDocument();

  picker.selection = "/elsewhere/previous";
  await user.click(screen.getByRole("button", { name: "Choose save directory" }));
  await user.click(screen.getByRole("button", { name: "Select test directory" }));
  expect(within(saveDirectory()).getByText("/elsewhere/previous")).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "Return" }));
  await user.click(screen.getByRole("button", { name: "Validate" }));
  await screen.findByRole("button", { name: "Align" });
  expect(within(saveDirectory()).getByText("/data/run")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Align" }));
  await waitFor(() => expect(api.start).toHaveBeenCalledWith(expect.objectContaining({ saveDir: "/data/run" })));
});

it("takes any XY pixel size and turns the fine fit on by default only for small pixels", async () => {
  const user = userEvent.setup();
  api.validate.mockResolvedValue({ valid: true, reasons: [], pairs: [pairOf("/data/InLens", "/data/ESB")] });
  api.start.mockResolvedValue(["align-1"]);
  picker.selection = "/data/InLens";
  render(<AlignPage />);
  await validate(user);
  await screen.findByRole("button", { name: "Align" });
  const xy = screen.getByLabelText("XY pixel size (nm)");
  const fine = screen.getByRole("checkbox", { name: "Fine fit" });
  expect(fine).toBeChecked();
  await user.clear(xy);
  await user.type(xy, "2.5");
  expect(fine).not.toBeChecked();
  await user.clear(xy);
  await user.type(xy, "2");
  expect(fine).toBeChecked();
  // Once chosen by hand, the fine fit no longer follows the pixel size.
  await user.click(fine);
  await user.clear(xy);
  await user.type(xy, "1.5");
  expect(fine).not.toBeChecked();
  await user.clear(xy);
  await user.type(xy, "10");
  await user.click(screen.getByRole("button", { name: "Align" }));
  await waitFor(() =>
    expect(api.start).toHaveBeenCalledWith(
      expect.objectContaining({ options: expect.objectContaining({ xyNm: 10, fineFit: false }) }),
    ),
  );
  await user.clear(xy);
  await user.type(xy, "0");
  api.start.mockClear();
  await user.click(screen.getByRole("button", { name: "Align" }));
  expect(await screen.findByText(/XY pixel size must be a finite number/)).toBeInTheDocument();
  expect(api.start).not.toHaveBeenCalled();
});

it("offers each set's type, all 8-bit or all 16-bit when the sets differ", () => {
  expect(savedBitChoices([8, 16]).options.map((option) => option.label)).toEqual([
    "Keep each set's type",
    "All 8-bit",
    "All 16-bit",
  ]);
  expect(savedBitChoices([16, 16]).options.map((option) => option.value)).toEqual(["8", "keep"]);
  expect(savedBitChoices([8]).intro).toBe("Your data is 8-bit.");
});

it("rejects empty lower quantile on 16-bit data and clears queued message on output-name edit", async () => {
  const user = userEvent.setup();
  api.validate.mockResolvedValue({
    valid: true,
    reasons: [],
    pairs: [
      {
        index: 0,
        valid: true,
        reasons: [],
        primary: { path: "/data/InLens", dtype: "uint16" },
        secondary: null,
      },
    ],
  });
  api.start.mockResolvedValue(["align-1"]);
  picker.selection = "/data/InLens";
  render(<AlignPage />);
  await validate(user);
  await screen.findByRole("button", { name: "Align" });

  const lower = screen.getByLabelText("Lower quantile");
  await user.clear(lower);
  await user.click(screen.getByRole("button", { name: "Align" }));
  expect(await screen.findByText(/Lower and upper quantile must satisfy/)).toBeInTheDocument();
  expect(api.start).not.toHaveBeenCalled();

  await user.type(lower, "0.0001");
  await waitFor(() => expect(screen.getByRole("checkbox", { name: "GPU 0" })).toBeChecked());
  await user.click(screen.getByRole("button", { name: "Align" }));
  expect(await screen.findByText("Align job queued.")).toBeInTheDocument();

  const outputName = screen.getByRole("textbox", { name: "Set 1 primary detector output folder" });
  await user.type(outputName, "_2");
  expect(screen.queryByText("Align job queued.")).not.toBeInTheDocument();
});
