import { MemoryRouter } from "react-router";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({
  fetchConfig: vi.fn(),
  fetchDatasets: vi.fn(),
  validate: vi.fn(),
  start: vi.fn(),
  open: vi.fn(),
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
    openNeuroglancerDataset: api.open,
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

  it("marks a region with a box and colors a segmentation layer", async () => {
    picker.paths = ["/data/volume", "/data/labels"];
    const inspected = [
      {
        name: "raw",
        kind: "image",
        sourceDir: "/data/volume",
        tifCount: 2,
        dtype: "uint8",
        xyzShape: [8, 8, 2],
        xyzOffset: [0, 0, 0],
        color: null,
      },
      {
        name: "layer_2",
        kind: "segmentation",
        sourceDir: "/data/labels",
        tifCount: 2,
        dtype: "uint8",
        xyzShape: [8, 8, 2],
        xyzOffset: [0, 0, 0],
        color: "#f28c28",
      },
    ];
    api.validate.mockResolvedValue({
      ...validationResponse,
      layers: inspected,
      boxes: [{ name: "crop", xyzOffset: [2, 3, 1], xyzShape: [4, 4, 1] }],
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
    // Only segmentation layers take a color.
    expect(screen.queryByRole("textbox", { name: /^Color/ })).not.toBeInTheDocument();
    await user.selectOptions(screen.getAllByRole("combobox", { name: /^Type/ })[1], "segmentation");
    await user.type(screen.getByRole("textbox", { name: /^Color/ }), "#F28C28");

    await user.click(screen.getByRole("button", { name: "Add box" }));
    const boxName = screen.getAllByRole("textbox", { name: /^Name/ })[2];
    await user.clear(boxName);
    await user.type(boxName, "crop");
    for (const [label, value] of [
      ["Offset X", "2"],
      ["Offset Y", "3"],
      ["Offset Z", "1"],
      ["Size X", "4"],
      ["Size Y", "4"],
    ]) {
      // The box's fields come after the layers' own offset fields.
      const fields = screen.getAllByRole("spinbutton", { name: new RegExp(`^${label}`) });
      fireEvent.change(fields[fields.length - 1], { target: { value } });
    }

    await user.click(screen.getByRole("button", { name: "Validate" }));
    expect(await screen.findByText("color #f28c28")).toBeInTheDocument();
    expect(screen.getByText("XYZ 4 x 4 x 1")).toBeInTheDocument();
    expect(api.validate.mock.calls[0][0].boxes).toEqual([
      { name: "crop", offsetXyz: { x: 2, y: 3, z: 1 }, sizeXyz: { x: 4, y: 4, z: 1 } },
    ]);

    // A box that leaves the first layer is caught before the server sees it.
    const sizeX = screen.getAllByRole("spinbutton", { name: /^Size X/ })[0];
    fireEvent.change(sizeX, { target: { value: "7" } });
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Box crop: at X, Y, Z 2, 3, 1 it does not fit inside the first layer (XYZ 8 x 8 x 2).",
    );
    fireEvent.change(sizeX, { target: { value: "4" } });

    await user.click(screen.getByRole("button", { name: "Convert" }));
    await waitFor(() => expect(api.start).toHaveBeenCalledTimes(1));
    const payload = api.start.mock.calls[0][0];
    expect(payload.layers[1]).toEqual(expect.objectContaining({ kind: "segmentation", color: "#F28C28" }));
    expect(payload.boxes).toEqual([{ name: "crop", offsetXyz: { x: 2, y: 3, z: 1 }, sizeXyz: { x: 4, y: 4, z: 1 } }]);
  });

  it("opens a dataset's boxes with its layers", async () => {
    api.fetchDatasets.mockResolvedValue({
      libraryRoot: "/data/library",
      datasets: [
        {
          schema_version: 2,
          dataset_id: "marked",
          slug: "marked",
          display_name: "Marked",
          created_at: "2026-11-30T00:00:00Z",
          updated_at: "2026-11-30T00:00:00Z",
          status: "ready",
          voxel_size_nm_xyz: { x: 1, y: 1, z: 1 },
          shape_xyz: { x: 8, y: 8, z: 2 },
          layers: [
            {
              id: "raw",
              name: "raw",
              kind: "image",
              relative_path: "raw",
              dtype: "uint8",
              shape_xyz: { x: 8, y: 8, z: 2 },
              multiscale_levels: 1,
            },
            {
              id: "labels",
              name: "labels",
              kind: "segmentation",
              relative_path: "labels",
              dtype: "uint8",
              shape_xyz: { x: 8, y: 8, z: 2 },
              multiscale_levels: 1,
              rendering: { color: "#f28c28" },
            },
          ],
          boxes: [
            { id: "crop", name: "crop", offset_xyz: { x: 2, y: 3, z: 1 }, shape_xyz: { x: 4, y: 4, z: 1 } },
            { id: "inset", name: "inset", offset_xyz: { x: 0, y: 0, z: 0 }, shape_xyz: { x: 2, y: 2, z: 1 } },
          ],
          conversion: {},
          cover_images: [],
          hashtags: [],
          voxel_hashtag: "#1x1x1nm",
          description: "",
        },
      ],
      hashtags: [],
      unreadable: [],
    });
    api.open.mockResolvedValue({ url: "https://viewer.example.test/", state: {} });
    const tab = { opener: {}, location: { href: "" }, close: vi.fn() };
    const openWindow = vi.spyOn(window, "open").mockReturnValue(tab as unknown as Window);
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );

    const boxes = await screen.findByRole("group", { name: "Boxes" });
    await user.click(within(boxes).getByRole("checkbox", { name: "inset" }));
    await user.click(screen.getByRole("button", { name: "Open in Neuroglancer" }));

    await waitFor(() => expect(api.open).toHaveBeenCalledTimes(1));
    expect(api.open.mock.calls[0][0].layerIds).toEqual(["raw", "labels", "crop"]);
    expect(tab.location.href).toBe("https://viewer.example.test/");
    openWindow.mockRestore();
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

  it("handles symlinked layers, post-validation boxes, decimal/empty number edits, queued banner clearing, and config retry", async () => {
    // First test Retry when initial config load fails.
    api.fetchConfig.mockRejectedValueOnce(new Error("Temporary config failure")).mockResolvedValueOnce({
      libraryRoot: "/data/library",
      defaults: {
        chunk_shape_zyx: [16, 256, 256],
        shard_shape_zyx: [128, 1024, 1024],
        compressor: "zstd",
        compressor_level: 1,
        verify_samples: 8,
      },
    });
    // Picker returns symlink path, backend returns canonical path.
    picker.paths = ["/data/symlink_raw"];
    api.validate.mockResolvedValue({
      ...validationResponse,
      layers: [
        {
          name: "raw",
          kind: "image",
          sourceDir: "/real/canonical_raw",
          tifCount: 2,
          dtype: "uint8",
          xyzShape: [8, 8, 2],
          xyzOffset: [0, 0, 0],
        },
      ],
      boxes: [],
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/neuroglancer"]}>
        <NeuroglancerPage />
      </MemoryRouter>,
    );

    expect(await screen.findByText(/Temporary config failure/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.queryByText(/Temporary config failure/)).not.toBeInTheDocument());

    await user.click(screen.getByRole("radio", { name: "Convert" }));
    await user.click(screen.getByRole("button", { name: "Choose" }));
    await user.click(screen.getByRole("button", { name: "Select test directory" }));

    // M20: clearing the last digit and typing a leading decimal works in Voxel X.
    const voxelX = screen.getByRole("spinbutton", { name: /^Voxel X/ });
    await user.clear(voxelX);
    expect(voxelX).toHaveValue(null);
    expect(screen.getByRole("alert")).toHaveTextContent("Voxel size values must all be finite and greater than zero.");
    await user.type(voxelX, ".5");
    expect(voxelX).toHaveValue(0.5);

    await user.click(screen.getByRole("button", { name: "Validate" }));
    expect(await screen.findByText("Conversion validation")).toBeInTheDocument();
    // M18: symlinked layer matches canonical validation and shows Valid (not Invalid).
    expect(screen.queryByText("Invalid")).not.toBeInTheDocument();

    // M18: adding a valid box after validation shows Valid, and exceeding extent shows Invalid.
    await user.click(screen.getByRole("button", { name: "Add box" }));
    expect(screen.queryByText("Invalid")).not.toBeInTheDocument();
    const sizeX = screen.getByRole("spinbutton", { name: /^Size X/ });
    await user.clear(sizeX);
    await user.type(sizeX, "99");
    expect(screen.getByText("Invalid")).toBeInTheDocument();
    await user.clear(sizeX);
    await user.type(sizeX, "4");
    expect(screen.queryByText("Invalid")).not.toBeInTheDocument();

    // M23: queued message clears on subsequent edits.
    await user.click(screen.getByRole("button", { name: "Convert" }));
    expect(await screen.findByText("Neuroglancer job queued.")).toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "Include TIFFs" }));
    expect(screen.queryByText("Neuroglancer job queued.")).not.toBeInTheDocument();
  });
});
