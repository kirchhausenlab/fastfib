import { MemoryRouter } from "react-router";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({
  fetchConfig: vi.fn(),
  fetchDatasets: vi.fn(),
  validate: vi.fn(),
  start: vi.fn(),
}));
const refreshJobs = vi.hoisted(() => vi.fn());
// Folders the directory picker hands out, in order; "/data/source" once they run out.
const picker = vi.hoisted(() => ({ paths: [] as string[] }));

vi.mock("../api/neuroglancer", async (importOriginal) => {
  const original = await importOriginal<typeof import("../api/neuroglancer")>();
  return {
    ...original,
    fetchNeuroglancerConfig: api.fetchConfig,
    fetchNeuroglancerDatasets: api.fetchDatasets,
    validateNeuroglancerConversion: api.validate,
    startNeuroglancerConversion: api.start,
  };
});

vi.mock("../components/JobsProvider", () => ({
  useJobs: () => ({ jobs: [], loading: false, error: null, refresh: refreshJobs }),
}));

vi.mock("../components/ServerDirectoryPicker", () => ({
  default: ({ open, onSelect }: { open: boolean; onSelect: (path: string) => void }) =>
    open ? (
      <button onClick={() => onSelect(picker.paths.shift() ?? "/data/source")}>Select test directory</button>
    ) : null,
}));

import NeuroglancerPage from "./NeuroglancerPage";

const validationResponse = {
  valid: true,
  reasons: [],
  conflicts: [],
  outputDir: "/data/library/fastfib_dataset",
  xyzShape: [8, 8, 2],
  layers: [
    {
      name: "raw",
      kind: "image",
      sourceDir: "/data/source",
      tifCount: 2,
      dtype: "uint8",
      xyzShape: [8, 8, 2],
      xyzOffset: [0, 0, 0],
    },
  ],
  libraryRoot: "/data/library",
  settings: {},
  validationId: "validation-token",
};

describe("Neuroglancer conversion workflow", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    picker.paths = [];
    api.fetchConfig.mockResolvedValue({
      libraryRoot: "/data/library",
      defaults: {
        chunk_shape_zyx: [16, 256, 256],
        shard_shape_zyx: [128, 1024, 1024],
        compressor: "zstd",
        compressor_level: 1,
        verify_samples: 8,
      },
    });
    api.fetchDatasets.mockResolvedValue({ libraryRoot: "/data/library", datasets: [], hashtags: [], unreadable: [] });
    api.validate.mockResolvedValue(validationResponse);
    api.start.mockResolvedValue(undefined);
  });

  it("retains source validation across metadata edits and remains on Convert after starting", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );

    await user.click(screen.getByRole("radio", { name: "Convert" }));
    await user.click(screen.getByRole("button", { name: "Choose" }));
    await user.click(screen.getByRole("button", { name: "Select test directory" }));
    await user.click(screen.getByRole("button", { name: "Validate" }));
    expect(await screen.findByText("Conversion validation")).toBeInTheDocument();

    const datasetName = screen.getByRole("textbox", { name: "Dataset name" });
    await user.clear(datasetName);
    await user.type(datasetName, "Renamed dataset");
    const saveName = screen.getByRole("textbox", { name: "Save name" });
    await user.clear(saveName);
    await user.type(saveName, "renamed_dataset");

    expect(screen.getByText("Conversion validation")).toBeInTheDocument();
    const start = screen.getByRole("button", { name: "Convert" });
    expect(start).toBeEnabled();
    await user.click(start);

    await waitFor(() => expect(api.start).toHaveBeenCalledTimes(1));
    expect(api.start.mock.calls[0][0]).toMatchObject({
      datasetName: "Renamed dataset",
      outputSlug: "renamed_dataset",
      validationId: "validation-token",
    });
    expect(screen.getByRole("radio", { name: "Convert" })).toHaveAttribute("aria-checked", "true");
    expect(screen.getByLabelText("Convert TIFF stacks")).toBeVisible();
  });

  it("places a smaller layer inside the first one at its offset", async () => {
    picker.paths = ["/data/volume", "/data/crop"];
    api.validate.mockResolvedValue({
      ...validationResponse,
      layers: [
        {
          name: "raw",
          kind: "image",
          sourceDir: "/data/volume",
          tifCount: 2,
          dtype: "uint8",
          xyzShape: [8, 8, 2],
          xyzOffset: [0, 0, 0],
        },
        {
          name: "layer_2",
          kind: "segmentation",
          sourceDir: "/data/crop",
          tifCount: 1,
          dtype: "uint8",
          xyzShape: [4, 4, 1],
          xyzOffset: [2, 3, 1],
        },
      ],
    });
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );

    await user.click(screen.getByRole("radio", { name: "Convert" }));
    await user.click(screen.getByRole("button", { name: "Add layer" }));
    for (const choose of screen.getAllByRole("button", { name: "Choose" })) {
      await user.click(choose);
      await user.click(screen.getByRole("button", { name: "Select test directory" }));
    }
    for (const [axis, value] of [
      ["X", "2"],
      ["Y", "3"],
      ["Z", "1"],
    ]) {
      const field = screen.getAllByRole("spinbutton", { name: new RegExp(`^Offset ${axis}`) })[1];
      await user.clear(field);
      await user.type(field, value);
    }
    await user.click(screen.getByRole("button", { name: "Validate" }));
    expect(await screen.findByText("at X, Y, Z 2, 3, 1")).toBeInTheDocument();
    expect(api.validate.mock.calls[0][0].layers).toEqual([
      expect.objectContaining({ sourceDir: "/data/volume", offsetXyz: { x: 0, y: 0, z: 0 } }),
      expect.objectContaining({ sourceDir: "/data/crop", offsetXyz: { x: 2, y: 3, z: 1 } }),
    ]);

    await user.click(screen.getByRole("button", { name: "Convert" }));
    await waitFor(() => expect(api.start).toHaveBeenCalledTimes(1));
    expect(api.start.mock.calls[0][0].layers[1].offsetXyz).toEqual({ x: 2, y: 3, z: 1 });
  });

  it("explains an offset the dataset cannot take", async () => {
    picker.paths = ["/data/volume", "/data/crop"];
    api.validate.mockResolvedValue({
      ...validationResponse,
      layers: [
        {
          name: "raw",
          kind: "image",
          sourceDir: "/data/volume",
          tifCount: 2,
          dtype: "uint8",
          xyzShape: [8, 8, 2],
          xyzOffset: [0, 0, 0],
        },
        {
          name: "layer_2",
          kind: "image",
          sourceDir: "/data/crop",
          tifCount: 1,
          dtype: "uint8",
          xyzShape: [4, 4, 1],
          xyzOffset: [0, 0, 0],
        },
      ],
    });
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );

    await user.click(screen.getByRole("radio", { name: "Convert" }));
    await user.click(screen.getByRole("button", { name: "Add layer" }));
    for (const choose of screen.getAllByRole("button", { name: "Choose" })) {
      await user.click(choose);
      await user.click(screen.getByRole("button", { name: "Select test directory" }));
    }
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Conversion validation");

    const cropX = screen.getAllByRole("spinbutton", { name: /^Offset X/ })[1];
    await user.clear(cropX);
    await user.type(cropX, "5");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Layer layer_2: at X, Y, Z 5, 0, 0 it does not fit inside the first layer (XYZ 8 x 8 x 2).",
    );

    await user.clear(cropX);
    await user.type(cropX, "4");
    const firstY = screen.getAllByRole("spinbutton", { name: /^Offset Y/ })[0];
    await user.clear(firstY);
    await user.type(firstY, "1");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Layer raw: the first layer sets the dataset's extent and must have offset 0, 0, 0.",
    );
  });

  it("discards an in-flight validation response after source data changes", async () => {
    let resolveValidation: (value: typeof validationResponse) => void = () => undefined;
    api.validate.mockReturnValue(
      new Promise((resolve) => {
        resolveValidation = resolve;
      }),
    );
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );

    await user.click(screen.getByRole("radio", { name: "Convert" }));
    await user.click(screen.getByRole("button", { name: "Choose" }));
    await user.click(screen.getByRole("button", { name: "Select test directory" }));
    await user.click(screen.getByRole("button", { name: "Validate" }));

    await user.click(screen.getByRole("button", { name: "Choose" }));
    await user.click(screen.getByRole("button", { name: "Select test directory" }));
    await act(async () => resolveValidation(validationResponse));

    expect(screen.queryByText("Conversion validation")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Convert" })).toBeDisabled();
  });

  it("filters the library by every chosen hashtag", async () => {
    api.fetchDatasets.mockResolvedValue({
      libraryRoot: "/data/library",
      datasets: [],
      hashtags: [
        { tag: "#1x1x1nm", count: 3, voxel: true },
        { tag: "#Mito", count: 2, voxel: false },
      ],
      unreadable: [],
    });
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );

    const filter = await screen.findByRole("group", { name: "Filter by hashtag" });
    const mito = within(filter).getByRole("button", { name: /#Mito/ });
    expect(mito).toHaveAttribute("aria-pressed", "false");
    await user.click(mito);
    await user.click(within(filter).getByRole("button", { name: /#1x1x1nm/ }));
    await waitFor(() =>
      expect(api.fetchDatasets).toHaveBeenLastCalledWith(expect.objectContaining({ hashtags: ["#Mito", "#1x1x1nm"] })),
    );
    expect(within(filter).getByRole("button", { name: /#Mito/ })).toHaveAttribute("aria-pressed", "true");

    await user.click(within(filter).getByRole("button", { name: "Clear" }));
    await waitFor(() => expect(api.fetchDatasets).toHaveBeenLastCalledWith(expect.objectContaining({ hashtags: [] })));
  });

  it("keeps Convert unavailable while the conversion defaults cannot be loaded", async () => {
    api.fetchConfig.mockRejectedValue(new Error("Neuroglancer config failed: 500 Internal Server Error"));
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );
    expect(await screen.findByText(/Neuroglancer config failed: 500 Internal Server Error/)).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "Convert" }));
    await user.click(screen.getByRole("button", { name: "Choose" }));
    await user.click(screen.getByRole("button", { name: "Select test directory" }));
    expect(screen.getByRole("button", { name: "Validate" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Convert" })).toBeDisabled();
    expect(api.validate).not.toHaveBeenCalled();
  });

  it("lists the datasets that could not be read, with their errors", async () => {
    api.fetchDatasets.mockResolvedValue({
      libraryRoot: "/data/library",
      datasets: [],
      hashtags: [],
      unreadable: [
        { datasetId: "broken", path: "/data/library/broken/manifest.json", error: "manifest.json is not valid JSON." },
      ],
    });
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("1 dataset could not be read:");
    expect(alert).toHaveTextContent("/data/library/broken/manifest.json: manifest.json is not valid JSON.");
  });

  it("asks for the filtered library once typing pauses", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );
    await waitFor(() => expect(api.fetchDatasets).toHaveBeenCalledTimes(1));
    await user.type(screen.getByRole("textbox", { name: "Filter" }), "mito");
    await waitFor(() =>
      expect(api.fetchDatasets).toHaveBeenLastCalledWith(expect.objectContaining({ filter: "mito" })),
    );
    expect(api.fetchDatasets).toHaveBeenCalledTimes(2);
  });
});
