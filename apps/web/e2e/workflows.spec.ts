import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { Buffer } from "node:buffer";

const now = 1_787_393_600_000;

async function expectNoAccessibilityViolations(page: Page) {
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations, JSON.stringify(violations, null, 2)).toEqual([]);
}

/** A folder as /api/align/validate-datasets reports it. */
const datasetItem = (path: string) => ({
  path,
  resolvedPath: path,
  valid: true,
  reasons: [],
  tifCount: 4,
  shape2d: [64, 64],
  dtype: "uint8",
});

/** Only the API is mocked; the app's own modules (such as /src/api/) load from Vite. */
const isApiRequest = (url: URL) => url.pathname.startsWith("/api/");

async function mockApi(page: Page) {
  await page.route(isApiRequest, async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;

    if (path === "/api/jobs/list") {
      return route.fulfill({
        json: {
          nowMs: now,
          jobs: [
            {
              jobId: "job-1",
              type: "roi-save",
              status: "running",
              createdAtMs: now - 90_000,
              startedAtMs: now - 80_000,
              finishedAtMs: null,
              processed: 42,
              total: 100,
              error: null,
              current: "plane 42",
              saveDir: "/srv/processed",
              datasets: [{ source_dir: "/srv/raw/sample", save_to: "sample_roi" }],
              roi: { x0: 0, x1: 1024, y0: 0, y1: 768, z0: 0, z1: 100 },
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
            },
          ],
        },
      });
    }
    if (path === "/api/status/cpu") {
      return route.fulfill({
        json: { totalCores: 32, activeCores: 8, averageUtilizationPct: 25, sampleWindowMs: 250 },
      });
    }
    if (path === "/api/status/gpus") {
      return route.fulfill({
        json: {
          nvidiaSmiAvailable: true,
          gpus: [
            { index: 0, name: "GPU", memoryUsedMiB: 4096, memoryTotalMiB: 24576 },
            { index: 1, name: "GPU", memoryUsedMiB: 0, memoryTotalMiB: 24576 },
          ],
        },
      });
    }
    if (path === "/api/jobs/denoise/defaults") {
      const twoD = url.searchParams.get("dimension") === "2d";
      return route.fulfill({
        json: {
          base_finetune_batch_size: twoD ? 128 : 8,
          base_finetune_iterations: 2000,
          deblur_finetune_batch_size: twoD ? 128 : 4,
          deblur_finetune_iterations: 2000,
          inference_batch_size: twoD ? 256 : 8,
          inference_quantiles: [0.01, 0.98],
        },
      });
    }
    if (path === "/api/jobs/denoise/bundled-models") {
      return route.fulfill({
        // This mock bundles only the 3D SE → BSE models, so 2D and BSE → SE show as unavailable.
        json: (["3d"] as const).flatMap((dimension) =>
          (
            [
              ["1 nm", 6],
              ["5 nm", 2],
            ] as const
          ).map(([name, sigma]) => ({
            id: `${dimension}-${name.replace(" ", "")}-se-bse`,
            label: `${dimension.toUpperCase()} ${name} SE → BSE`,
            dimension,
            name,
            direction: "se-bse",
            sigmaMax: Array(dimension === "2d" ? 2 : 3).fill(sigma),
            error: null,
          })),
        ),
      });
    }
    if (path === "/api/align/settings") {
      return route.fulfill({
        json: {
          settings: [
            {
              name: "acceptance_reduction",
              kind: "float",
              default: 0.1,
              description: "Minimum error reduction of the accepting band for a deformed slice to be corrected.",
            },
            { name: "acceptance_z", kind: "float", default: 3.0, description: "Minimum row-wise z of that reduction." },
            {
              name: "harm_z",
              kind: "float",
              default: 3.0,
              description: "A band whose error rises with row-wise z below minus this value is made rigid.",
            },
            {
              name: "harm_rise",
              kind: "float",
              default: 0.05,
              description: "A band whose error rises by more than this fraction is made rigid.",
            },
            {
              name: "strip_rows",
              kind: "int",
              default: 16,
              description: "Rows per evidence strip of the deformation fit.",
            },
            {
              name: "acceptance_band_rows",
              kind: "int",
              default: 64,
              description: "Rows per acceptance band of the deformation fit.",
            },
            {
              name: "max_reference",
              kind: "int",
              default: 3,
              description: "How many slices away a settled reference slice may be.",
            },
            {
              name: "separations",
              kind: "ints",
              default: [2, 4, 8, 16],
              description: "Slices this far apart are also matched directly for the multi-separation solve.",
            },
            {
              name: "far_radius",
              kind: "int",
              default: 12,
              description: "Pixels searched around the summed adjacent shifts when matching slices 2 to 16 apart.",
            },
            {
              name: "robust_px",
              kind: "float",
              default: 0.25,
              description: "Smallest residual (px) at which a shift measurement starts to lose weight in the solve.",
            },
            {
              name: "vote_bands",
              kind: "int",
              default: 8,
              description: "Every shift of the solve is the middle value of the matches of this many bands of rows.",
            },
            {
              name: "vote_min",
              kind: "int",
              default: 3,
              description: "With fewer matched bands a pair has no voted shift of its own.",
            },
            {
              name: "vote_radius",
              kind: "int",
              default: 8,
              description: "Pixels searched around the whole-image shift when matching a band.",
            },
            {
              name: "band_passes",
              kind: "ints",
              default: [8, 16],
              description: "Band correction: the image height is cut into this many bands, pass after pass.",
            },
            {
              name: "band_reach",
              kind: "int",
              default: 3,
              description: "Band correction: neighbours up to this many slices away on both sides are compared.",
            },
            {
              name: "lean_slices",
              kind: "float",
              default: 300.0,
              description: "Lean removal: Gaussian width (slices) of the local straight line taken as the slow drift.",
            },
            {
              name: "depth_block_nm",
              kind: "float",
              default: 8.0,
              description: "Depth: images are averaged over square blocks of about this size (nm) before comparison.",
            },
            {
              name: "damaged_spreads",
              kind: "float",
              default: 6.0,
              description: "Depth: a slice this many robust spreads less like both neighbours is treated as damaged.",
            },
            {
              name: "suspect_steps",
              kind: "float",
              default: 4.0,
              description: "Depth: a step thicker than this many nominal steps is reported as suspect.",
            },
            {
              name: "min_step_share",
              kind: "float",
              default: 0.02,
              description: "Depth: a step is never thinner than this share of the nominal step.",
            },
            {
              name: "ruler_window",
              kind: "int",
              default: 32,
              description: "Depth: slices on either side over which the sideways ruler is the median.",
            },
            {
              name: "ceiling_window",
              kind: "int",
              default: 15,
              description: "Depth: slices on either side for the local likeness of neighbours.",
            },
            {
              name: "depth_smoothing",
              kind: "float",
              default: 3.0,
              description: "Depth: penalty on the step thickness changing abruptly.",
            },
          ],
        },
      });
    }
    if (path === "/api/fs/list") {
      const requestedPath = url.searchParams.get("path") ?? "/";
      return route.fulfill({
        json: {
          path: requestedPath,
          rootPath: "/",
          parentPath: requestedPath === "/" ? null : "/",
          page: 1,
          pageSize: 200,
          total: 2,
          sort: url.searchParams.get("sort") ?? "name",
          order: url.searchParams.get("order") ?? "asc",
          includeHidden: false,
          dirsOnly: true,
          items: [
            { name: "raw", path: "/raw", isDir: true, isSymlink: false, mtimeMs: now },
            { name: "processed", path: "/processed", isDir: true, isSymlink: false, mtimeMs: now - 1000 },
          ],
        },
      });
    }
    if (path === "/api/preprocess/validate-datasets") {
      return route.fulfill({
        json: {
          valid: true,
          reasons: [],
          tifCountExpected: 100,
          xyzShapeExpected: [1024, 768, 100],
          datasets: [
            {
              path: "/raw",
              resolvedPath: "/raw",
              valid: true,
              reasons: [],
              tifCount: 100,
              shape2d: [768, 1024],
              dtype: "uint16",
              firstPixelValue: 0,
              preprocessCapabilities: {
                reducedPage: { status: "available", pageIndex: 1, shape2d: [96, 128] },
                fibicsBbox: {
                  available: true,
                  cval: 0,
                  runs: [{ kind: "bbox", z0: 0, z1: 100, x0: 100, y0: 80, x1: 900, y1: 680 }],
                },
              },
            },
          ],
        },
      });
    }
    if (path === "/api/preprocess/preview-primary") {
      return route.fulfill({
        contentType: "application/octet-stream",
        headers: {
          "X-FastFIB-Width": "128",
          "X-FastFIB-Height": "96",
          "X-FastFIB-Source": "full-sampled",
          "X-FastFIB-Source-X0": "0",
          "X-FastFIB-Source-Y0": "0",
          "X-FastFIB-Source-X1": "1024",
          "X-FastFIB-Source-Y1": "768",
          "X-FastFIB-Z": "49",
        },
        body: Buffer.alloc(128 * 96, 92),
      });
    }
    if (path === "/api/jobs/roi-save/start") {
      return route.fulfill({ json: { jobId: "queued-roi" } });
    }
    if (path === "/api/neuroglancer/config") {
      return route.fulfill({
        json: {
          libraryRoot: "/srv/neuroglancer",
          defaults: {
            chunk_shape_zyx: [16, 256, 256],
            shard_shape_zyx: [128, 1024, 1024],
            compressor: "zstd",
            compressor_level: 1,
            verify_samples: 8,
          },
        },
      });
    }
    if (/^\/api\/neuroglancer\/data\/[^/]+\/metadata\/cover\/[^/]+\.png$/.test(path)) {
      return route.fulfill({
        contentType: "image/svg+xml",
        body: '<svg xmlns="http://www.w3.org/2000/svg" width="96" height="64"><rect width="96" height="64" fill="#fff"/><rect x="6" y="4" width="84" height="56" fill="#777"/><circle cx="40" cy="30" r="18" fill="#ccc"/></svg>',
      });
    }
    if (path === "/api/neuroglancer/datasets") {
      return route.fulfill({
        json: {
          libraryRoot: "/srv/neuroglancer",
          unreadable: [],
          datasets: [
            {
              schema_version: 2,
              dataset_id: "sample-volume",
              slug: "sample-volume",
              display_name: "Sample volume",
              created_at: "2026-08-21T13:00:00Z",
              updated_at: "2026-08-22T13:00:00Z",
              status: "ready",
              voxel_size_nm_xyz: { x: 5, y: 5, z: 10 },
              shape_xyz: { x: 2048, y: 1536, z: 420 },
              layers: [
                {
                  id: "raw",
                  name: "raw",
                  kind: "image",
                  relative_path: "raw",
                  dtype: "uint8",
                  shape_xyz: { x: 2048, y: 1536, z: 420 },
                  multiscale_levels: 4,
                },
              ],
              conversion: {},
              cover_images: [{ layer_id: "raw", relative_path: "metadata/cover/raw.png" }],
              hashtags: ["#fibsem", "#sample"],
              voxel_hashtag: "#5x5x10nm",
              description: "Validated acquisition volume.",
            },
            {
              schema_version: 2,
              dataset_id: "segmented-cell",
              slug: "segmented-cell",
              display_name: "Segmented cell",
              created_at: "2026-09-02T09:00:00Z",
              updated_at: "2026-09-03T09:00:00Z",
              status: "ready",
              voxel_size_nm_xyz: { x: 5, y: 5, z: 10 },
              shape_xyz: { x: 1024, y: 1024, z: 300 },
              layers: [
                {
                  id: "inlens",
                  name: "inlens",
                  kind: "image",
                  relative_path: "inlens",
                  dtype: "uint8",
                  shape_xyz: { x: 1024, y: 1024, z: 300 },
                  multiscale_levels: 3,
                },
                {
                  id: "denoised",
                  name: "denoised",
                  kind: "image",
                  relative_path: "denoised",
                  dtype: "uint8",
                  shape_xyz: { x: 1024, y: 1024, z: 300 },
                  multiscale_levels: 3,
                },
                {
                  id: "mito",
                  name: "mito",
                  kind: "segmentation",
                  relative_path: "mito",
                  dtype: "uint32",
                  shape_xyz: { x: 1024, y: 1024, z: 300 },
                  multiscale_levels: 3,
                  rendering: { color: "#f28c28" },
                },
              ],
              boxes: [
                {
                  id: "crop",
                  name: "crop",
                  offset_xyz: { x: 100, y: 200, z: 10 },
                  shape_xyz: { x: 500, y: 500, z: 50 },
                },
              ],
              conversion: {},
              cover_images: [
                { layer_id: "inlens", relative_path: "metadata/cover/inlens.png" },
                { layer_id: "denoised", relative_path: "metadata/cover/denoised.png" },
                { layer_id: "mito", relative_path: "metadata/cover/mito.png" },
              ],
              hashtags: ["#fibsem"],
              voxel_hashtag: "#5x5x10nm",
              description: "",
            },
          ],
          hashtags: [
            { tag: "#5x5x10nm", count: 2, voxel: true },
            { tag: "#fibsem", count: 2, voxel: false },
            { tag: "#sample", count: 1, voxel: false },
          ],
        },
      });
    }

    return route.fulfill({ status: 404, json: { detail: `Unmocked endpoint: ${path}` } });
  });
}

test.beforeEach(async ({ page }) => {
  page.on("pageerror", (error) => console.error(`Browser error: ${error.message}`));
  page.on("console", (message) => {
    if (message.type() === "error") console.error(`Browser console: ${message.text()}`);
  });
  page.on("response", (response) => {
    if (response.status() >= 400) console.error(`Browser response: ${response.status()} ${response.url()}`);
  });
  await mockApi(page);
});

test("the home page links to the public data and the lab", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  await page.goto("/");

  await expect(page.getByRole("heading", { name: "FastFIB", level: 1 })).toBeVisible();
  const dataLink = page.getByRole("link", { name: "publicly available data" });
  await expect(dataLink).toHaveAttribute(
    "href",
    "https://kirchhausenlab.github.io/tklab_data_explorer/projects/fastfib/",
  );
  await expect(dataLink).toHaveAttribute("target", "_blank");
  await expect(page.getByRole("link", { name: "Kirchhausen Lab" })).toHaveAttribute(
    "href",
    "https://github.com/kirchhausenlab",
  );
});

test("preprocess validates a set and queues the ROI save", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  await page.goto("/");
  await page.getByRole("link", { name: "Preprocess" }).click();
  await expect(page).toHaveURL(/\/preprocess$/);
  await expect(page.getByRole("heading", { name: "Preprocess" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Set of paired detectors", exact: true })).toBeVisible();
  await expect(page.getByText("Secondary detector (BSE / ESB, optional)", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Add detector set" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Add dataset" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Choose directory" })).toHaveCount(2);
  await expect(page.getByRole("complementary", { name: "Activity" })).toBeVisible();
  await expect(page.getByText("Save ROI", { exact: true })).toBeVisible();
  await page.getByText("Round down shapes", { exact: true }).hover();
  const optionTooltip = page.getByRole("tooltip", {
    name: "Trim detector stacks to their shared dimensions when their shapes differ slightly.",
  });
  await expect(optionTooltip).toBeVisible();
  await page.screenshot({ path: "test-results/preprocess-option-tooltip-light-wide.png", fullPage: true });
  await page.getByRole("heading", { name: "Preprocess" }).hover();
  await expect(optionTooltip).toBeHidden();
  await expectNoAccessibilityViolations(page);
  await page.screenshot({ path: "test-results/preprocess-light-wide.png", fullPage: true });

  await page.getByRole("button", { name: "Choose directory" }).first().click();
  await expect(page.getByRole("dialog", { name: "Choose the primary detector directory" })).toBeVisible();
  await page.waitForTimeout(50);
  await page.screenshot({ path: "test-results/directory-picker-light-wide.png", fullPage: true });
  await page.getByRole("button", { name: "raw/" }).click();
  await page.getByRole("button", { name: "Use this directory" }).click();
  await expect(page.getByText("/raw", { exact: true })).toBeVisible();
  const validationRequest = page.waitForRequest("**/api/preprocess/validate-datasets");
  await page.getByRole("button", { name: "Validate" }).click();
  expect((await validationRequest).postDataJSON()).toEqual({ paths: ["/raw"] });
  await page.getByRole("button", { name: "Start preprocessing" }).click();
  await page.getByRole("button", { name: "Use metadata" }).click();
  await expect(page.getByRole("heading", { name: "Crop" })).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "1) Visualize the planes" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "2) Select the XYZ ROI bounds" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "3) Make changes to the data" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "4) Choose where to save" })).toBeVisible();
  await expect(page.getByText("XYZ shape: 1024 x 768 x 100", { exact: true })).toBeVisible();
  // The validated detector set stays above the preprocessing steps and can be collapsed.
  await expect(page.getByRole("heading", { name: "Sets of paired detectors" })).toBeVisible();
  await page.getByRole("button", { name: "Collapse" }).click();
  await expect(page.getByRole("button", { name: "Expand" })).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByText("XYZ [1024, 768, 100]")).toHaveCount(0);
  await page.getByRole("button", { name: "Expand" }).click();
  await expect(page.getByText("Selected ROI bounds", { exact: true })).toHaveCount(0);
  await expect(page.getByText("Save outputs", { exact: true })).toHaveCount(0);
  // Resizing is off unless asked for; its factors wait, disabled, at 2.0.
  await expect(page.getByRole("checkbox", { name: "Resize the XY planes" })).not.toBeChecked();
  await expect(page.getByRole("spinbutton", { name: "X scale factor" })).toHaveValue("2.0");
  await expect(page.getByRole("spinbutton", { name: "Y scale factor" })).toHaveValue("2.0");
  await expect(page.getByRole("spinbutton", { name: "X scale factor" })).toBeDisabled();
  const outputRow = page.getByRole("textbox", { name: "/raw output folder" }).locator("..");
  await expect(outputRow.getByText("Save", { exact: true })).toBeVisible();
  await expect(outputRow.getByText("/raw", { exact: true })).toBeVisible();
  await expect(outputRow.getByText("to", { exact: true })).toBeVisible();
  // 16-bit data: remain by default, masked pixels at 65535, and the cval pre-filled from the first pixel.
  await expect(page.getByText("Your data is 16-bit (uint16).", { exact: true })).toBeVisible();
  await expect(page.getByRole("radio", { name: "Remain in 16-bit" })).toHaveAttribute("aria-checked", "true");
  await expect(
    page.getByText("Note: masked pixels will have value 65535. Denoise accepts 8-bit data only.", { exact: true }),
  ).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Mask cval" })).toHaveValue("0");
  await expect(page.getByRole("checkbox", { name: "Invert LUT" })).toBeChecked();
  await expect(page.getByRole("spinbutton", { name: "Lower quantile" })).toHaveCount(0);
  await page.getByRole("radio", { name: "Convert to 8-bit" }).click();
  await expect(page.getByRole("spinbutton", { name: "Lower quantile" })).toHaveValue("0.0001");
  await expect(page.getByRole("spinbutton", { name: "Upper quantile" })).toHaveValue("0.9999");
  await expect(page.getByText("Note: masked pixels will have value 255.", { exact: true })).toBeVisible();
  await expect(page.getByRole("checkbox", { name: "Add padding" })).not.toBeChecked();
  await expect(page.getByRole("spinbutton", { name: "Padding" })).toHaveValue("20");
  await expect(page.getByRole("spinbutton", { name: "Padding" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Queue ROI" })).toHaveCount(0);
  const matchLabel = page.getByText("Match X and Y to:", { exact: true });
  const unionButton = page.getByRole("button", { name: "Union bbox" });
  await expect(matchLabel).toBeVisible();
  await expect(unionButton).toBeVisible();
  const matchLabelBox = await matchLabel.boundingBox();
  const unionButtonBox = await unionButton.boundingBox();
  if (!matchLabelBox || !unionButtonBox) throw new Error("Expected visible match controls");
  expect(matchLabelBox.y).toBeLessThan(unionButtonBox.y);
  await expect(page.getByRole("img", { name: "Crop selection" })).toBeVisible();
  await expect(page.getByText("Loading preview…")).toBeHidden();
  await page.screenshot({ path: "test-results/preprocess-crop-light-wide.png", fullPage: true });

  const saveRequest = page.waitForRequest("**/api/jobs/roi-save/start?queue=true");
  await page.getByRole("button", { name: "Save ROI" }).click();
  const savePayload = (await saveRequest).postDataJSON();
  expect(savePayload.interpolate_x).toBe(1);
  expect(savePayload.interpolate_y).toBe(1);
  expect(savePayload.mask_cval).toBe(0);
  expect(savePayload.output_bits).toBe(8);
  expect(savePayload.window_quantiles).toEqual([0.0001, 0.9999]);
});

test("workflow pages share the detector-set input across navigation", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  await page.goto("/preprocess");
  await page.getByRole("link", { name: "Align" }).click();
  const activeWorkflow = page.locator('main > [aria-hidden="false"]');
  await expect(page.getByRole("heading", { name: "Align", exact: true })).toBeVisible();
  await expect(activeWorkflow.getByRole("heading", { name: "Set of paired detectors", exact: true })).toBeVisible();
  await expect(activeWorkflow.getByText("Primary detector (SE / InLens)", { exact: true })).toBeVisible();
  await expect(activeWorkflow.getByText("Secondary detector (BSE / ESB, optional)", { exact: true })).toBeVisible();
  await page.screenshot({ path: "test-results/align-light-wide.png", fullPage: true });
  await page.getByRole("link", { name: "Denoise" }).click();
  await expect(page.getByRole("heading", { name: "Denoise" })).toBeVisible();
  await expect(activeWorkflow.getByRole("heading", { name: "Set of paired detectors", exact: true })).toBeVisible();
  await expect(activeWorkflow.getByText("Primary detector (SE / InLens)", { exact: true })).toBeVisible();
  await expect(activeWorkflow.getByText("Secondary detector (BSE / ESB, optional)", { exact: true })).toBeVisible();
  await page.screenshot({ path: "test-results/denoise-light-wide.png", fullPage: true });
});

test("neuroglancer converts and browses the library", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  await page.goto("/preprocess");
  await page.getByRole("link", { name: "Neuroglancer" }).click();
  await expect(page.getByRole("heading", { name: "Sample volume" })).toBeVisible();
  await page.getByRole("radio", { name: "Convert" }).click();
  await expect(page.getByRole("heading", { name: "Convert TIFF stacks" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Queue" })).toHaveCount(0);
  await expect(page.getByRole("textbox", { name: "Description (Markdown)" })).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Hashtags" })).toBeVisible();
  // TIFF copies are off unless asked for.
  await expect(page.getByRole("checkbox", { name: "Include TIFFs" })).not.toBeChecked();
  await page.getByText("Advanced options", { exact: true }).click();
  await expect(page.getByRole("spinbutton", { name: "Compression level" })).toBeVisible();
  await page.screenshot({ path: "test-results/neuroglancer-convert-advanced-light-wide.png", fullPage: true });
  await page.getByRole("combobox", { name: "Compressor" }).selectOption("none");
  await expect(page.getByRole("spinbutton", { name: "Compression level" })).toHaveCount(0);
  await page.getByRole("combobox", { name: "Compressor" }).selectOption("zstd");
  await page.screenshot({ path: "test-results/neuroglancer-convert-light-wide.png", fullPage: true });
  // A segmentation layer takes a color; a box marks a region without data.
  await page.getByRole("button", { name: "Add layer" }).click();
  await page.getByRole("combobox", { name: /^Type/ }).nth(1).selectOption("segmentation");
  await page.getByRole("textbox", { name: /^Color/ }).fill("#f28c28");
  await expect(page.getByLabel("Pick the color of layer_2")).toHaveValue("#f28c28");
  await page.getByRole("button", { name: "Add box" }).click();
  await expect(page.getByRole("spinbutton", { name: /^Size X/ })).toHaveValue("1");
  await expectNoAccessibilityViolations(page);
  await page.screenshot({ path: "test-results/neuroglancer-convert-boxes-light-wide.png", fullPage: true });
  await page.getByRole("radio", { name: "Library" }).click();
  await expect(page.getByRole("heading", { name: "Sample volume" })).toBeVisible();
  const fibsemFilter = page.getByRole("group", { name: "Filter by hashtag" }).getByRole("button", { name: /#fibsem/ });
  await fibsemFilter.click();
  await expect(fibsemFilter).toHaveAttribute("aria-pressed", "true");
  await expect(fibsemFilter).toHaveText("#fibsem2");
  await fibsemFilter.click();
  await page.getByRole("button", { name: /Segmented cell/ }).click();
  await expect(page.getByRole("heading", { name: "Segmented cell" })).toBeVisible();
  await expect(page.getByRole("group", { name: "Segmentations" }).getByText("mito", { exact: true })).toBeVisible();
  await expect(page.getByRole("group", { name: "Boxes" }).getByRole("checkbox", { name: "crop" })).toBeChecked();
  await expect(page.getByText("Segmentation 3D helper", { exact: true })).toBeVisible();
  await expect(page.getByText("09/03/26", { exact: true })).toBeVisible();
  await expect(page.getByText("5x5x10nm - 1024 x 1024 x 300 voxels", { exact: true })).toBeVisible();
  // Several image layers: the second (usually denoised) comes first; segmentation covers are skipped.
  const cellPreview = page.locator("a[data-mode]");
  await expect(cellPreview).toHaveAttribute(
    "href",
    "/api/neuroglancer/data/segmented-cell/metadata/cover/denoised.png",
  );
  await expect(cellPreview.getByText("denoised", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Next layer preview" }).click();
  await expect(cellPreview).toHaveAttribute("href", "/api/neuroglancer/data/segmented-cell/metadata/cover/inlens.png");
  await page.getByRole("button", { name: "Next layer preview" }).click();
  await expect(cellPreview).toHaveAttribute(
    "href",
    "/api/neuroglancer/data/segmented-cell/metadata/cover/denoised.png",
  );
  await page.getByRole("button", { name: "Edit description and hashtags" }).click();
  const editor = page.getByRole("dialog", { name: "Edit description and hashtags" });
  await expect(editor.getByRole("textbox", { name: "Description (Markdown)" })).toHaveValue("");
  await expect(editor.getByRole("textbox", { name: "Hashtags" })).toHaveValue("#fibsem");
  await editor.getByRole("button", { name: "Cancel" }).click();
  await page.screenshot({ path: "test-results/neuroglancer-library-light-wide.png", fullPage: true });
  await page.getByRole("button", { name: /Sample volume/ }).click();
  await expect(page.getByRole("heading", { name: "Sample volume" })).toBeVisible();
  await expect(page.getByRole("img", { name: "raw preview" })).toHaveJSProperty("complete", true);
  const preview = page.getByRole("link", { name: "Open the raw preview image" });
  await expect(preview).toHaveAttribute("href", "/api/neuroglancer/data/sample-volume/metadata/cover/raw.png");
  await expect(page.getByRole("button", { name: "Next layer preview" })).toHaveCount(0);
  await expect(preview).toHaveAttribute("data-mode", "fit");
  await preview.screenshot({ path: "test-results/neuroglancer-preview-fit.png" });
  await page.getByRole("radio", { name: "Full" }).click();
  await expect(preview).toHaveAttribute("data-mode", "full");
  await preview.screenshot({ path: "test-results/neuroglancer-preview-full.png" });
  await page.getByRole("radio", { name: "Fit" }).click();

  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.waitForTimeout(50);
  await expect(page.getByRole("button", { name: "Open in Neuroglancer" })).toBeVisible();
  await page.getByRole("group", { name: "Images" }).getByText("raw", { exact: true }).hover();
  const darkOptionTooltip = page.getByRole("tooltip", {
    name: "Include the raw layer when this dataset opens.",
  });
  await expect(darkOptionTooltip).toBeVisible();
  await expectNoAccessibilityViolations(page);
  await page.screenshot({ path: "test-results/neuroglancer-option-tooltip-dark-wide.png", fullPage: true });
  await page.getByRole("heading", { name: "Sample volume" }).hover();
  await expect(darkOptionTooltip).toBeHidden();
  await page.screenshot({ path: "test-results/neuroglancer-dark-wide.png", fullPage: true });
});

test("narrow activity uses an accessible drawer", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "mobile", "Narrow workflow coverage");
  await page.goto("/preprocess");

  await expect(page.getByRole("complementary", { name: "Activity" })).toBeHidden();
  await page.getByRole("button", { name: "Open activity" }).click();
  await expect(page.getByRole("complementary", { name: "Activity" })).toBeVisible();
  await expectNoAccessibilityViolations(page);
  await page.screenshot({ path: "test-results/preprocess-activity-narrow.png", fullPage: true });
  await page.getByRole("button", { name: "Close activity" }).last().click();
  await expect(page.getByRole("complementary", { name: "Activity" })).toBeHidden();
});

test("denoise submits the chosen output intensity quantiles", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  await page.route("**/api/align/validate-datasets", (route) =>
    route.fulfill({
      json: {
        valid: true,
        reasons: [],
        pairs: [
          {
            index: 0,
            valid: true,
            reasons: [],
            tifCountExpected: 100,
            xyzShapeExpected: [1024, 768, 100],
            primary: datasetItem("/raw"),
            secondary: datasetItem("/processed"),
            datasets: [],
          },
        ],
      },
    }),
  );
  const startRequests: unknown[] = [];
  await page.route("**/api/jobs/denoise/start?queue=true", (route) => {
    startRequests.push(route.request().postDataJSON());
    return route.fulfill({ json: { jobId: "denoise-1" } });
  });

  await page.goto("/denoise");
  const workflow = page.locator('main > [aria-hidden="false"]');
  for (const [slot, directory] of ["raw/", "processed/"].entries()) {
    await workflow.getByRole("button", { name: "Choose directory" }).nth(slot).click();
    await page.getByRole("button", { name: directory }).click();
    await page.getByRole("button", { name: "Use this directory" }).click();
  }
  await workflow.getByRole("button", { name: "Validate" }).click();
  await expect(workflow.getByRole("heading", { name: "Denoising workflow", exact: true })).toBeVisible();
  // Every model: Deblur off, strength at its sigma_max, output quantiles 0.01 / 0.98.
  const enable = workflow.getByRole("checkbox", { name: "Enable" });
  // One strength per axis of the model (Z, Y, X for 3D).
  const strength = workflow.getByRole("spinbutton", { name: "Strength Z (px)" });
  await expect(workflow.getByRole("radio", { name: "1 nm" })).toBeChecked();
  await expect(workflow.getByRole("radio", { name: "BSE → SE" })).toBeDisabled();
  await expect(workflow.getByRole("radio", { name: "2D" })).toBeDisabled();
  await expect(enable).not.toBeChecked();
  await expect(strength).toHaveValue("6");
  await workflow.getByText("Advanced options", { exact: true }).click();
  await page.screenshot({ path: "test-results/denoise-advanced-light-wide.png", fullPage: true });

  const deleteDataset = workflow.getByRole("checkbox", { name: "Delete preprocessed dataset at the end" });
  await expect(deleteDataset).toBeChecked();
  const lower = workflow.getByRole("spinbutton", { name: "Lower quantile" });
  const upper = workflow.getByRole("spinbutton", { name: "Upper quantile" });
  await expect(lower).toHaveValue("0.01");
  await expect(upper).toHaveValue("0.98");
  await workflow.getByRole("radio", { name: "5 nm" }).click();
  await expect(strength).toHaveValue("2");
  await expect(lower).toHaveValue("0.01");
  await expect(upper).toHaveValue("0.98");
  await expect(enable).not.toBeChecked();
  await workflow.getByRole("radio", { name: "1 nm" }).click();
  await expect(strength).toHaveValue("6");
  await enable.check();

  await lower.fill("0.5");
  await upper.fill("0.4");
  await workflow.getByRole("button", { name: "Run", exact: true }).click();
  await expect(workflow.getByRole("alert")).toHaveText(
    "Output intensity lower and upper quantile must satisfy 0 ≤ lower < upper ≤ 1.",
  );
  expect(startRequests).toHaveLength(0);

  await lower.fill("0.001");
  await upper.fill("0.999");
  // Anisotropic: less along Z.
  await workflow.getByRole("spinbutton", { name: "Strength Z (px)" }).fill("0");
  await workflow.getByRole("spinbutton", { name: "Strength Y (px)" }).fill("3");
  await workflow.getByRole("spinbutton", { name: "Strength X (px)" }).fill("3");
  await workflow.getByRole("radio", { name: "16-bit" }).click();
  await workflow.getByRole("button", { name: "Run", exact: true }).click();
  await expect.poll(() => startRequests.length).toBe(1);
  expect(startRequests[0]).toMatchObject({
    model_source: "bundled",
    bundled_model: "3d-1nm-se-bse",
    checkpoint_path: null,
    inference_quantiles: [0.001, 0.999],
    finetune: true,
    deblur: true,
    deblur_strength: [0, 3, 3],
    output_bits: 16,
    compress: false,
    gpu_indices: [0, 1],
    delete_dataset: true,
  });
  expect(startRequests[0]).not.toHaveProperty("metadata_output_name");
});

test("denoise fine-tunes a custom checkpoint read from its record", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  await page.route("**/api/align/validate-datasets", (route) =>
    route.fulfill({
      json: {
        valid: true,
        reasons: [],
        pairs: [
          {
            index: 0,
            valid: true,
            reasons: [],
            tifCountExpected: 100,
            xyzShapeExpected: [1024, 768, 100],
            primary: datasetItem("/raw"),
            secondary: datasetItem("/processed"),
            datasets: [],
          },
        ],
      },
    }),
  );
  await page.route("**/api/jobs/denoise/inspect-checkpoint", (route) =>
    route.fulfill({
      json: {
        path: "/runs/a/deblur/last.pt",
        kind: "deblur",
        dimension: "3d",
        sigmaMax: [2, 2, 2],
      },
    }),
  );
  const startRequests: Array<Record<string, unknown>> = [];
  await page.route("**/api/jobs/denoise/start?queue=true", (route) => {
    startRequests.push(route.request().postDataJSON());
    return route.fulfill({ json: { jobId: "denoise-1" } });
  });

  await page.goto("/denoise");
  const workflow = page.locator('main > [aria-hidden="false"]');
  for (const [slot, directory] of ["raw/", "processed/"].entries()) {
    await workflow.getByRole("button", { name: "Choose directory" }).nth(slot).click();
    await page.getByRole("button", { name: directory }).click();
    await page.getByRole("button", { name: "Use this directory" }).click();
  }
  await workflow.getByRole("button", { name: "Validate" }).click();
  await workflow.getByRole("radio", { name: "Custom" }).click();
  await workflow.getByRole("textbox", { name: "Checkpoint path" }).fill("/runs/a/deblur/last.pt");
  await expect(workflow.getByText("3D · deblur model (sigma_max 2, 2, 2)")).toBeVisible();
  for (const axis of ["Z", "Y", "X"]) {
    await expect(workflow.getByRole("spinbutton", { name: `Strength ${axis} (px)` })).toHaveValue("2");
  }
  await expect(workflow.getByRole("radio", { name: "Fine-tune and inference" })).toBeEnabled();
  await expect(workflow.getByRole("radio", { name: "Fine-tune and inference" })).toBeChecked();
  await expect(workflow.getByRole("checkbox", { name: "Enable" })).not.toBeChecked();
  await workflow.getByRole("checkbox", { name: "Enable" }).check();
  await expect(workflow.getByRole("spinbutton", { name: "Strength Z (px)" })).toBeEnabled();
  await page.screenshot({ path: "test-results/denoise-custom-light-wide.png", fullPage: true });
  await workflow.getByRole("button", { name: "Run", exact: true }).click();
  await expect.poll(() => startRequests.length).toBe(1);
  expect(startRequests[0]).toMatchObject({
    model_source: "saved",
    bundled_model: null,
    checkpoint_path: "/runs/a/deblur/last.pt",
    finetune: true,
    deblur: true,
    deblur_strength: [2, 2, 2],
  });
});

test("denoise with a custom base checkpoint cannot deblur", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  await page.route("**/api/align/validate-datasets", (route) =>
    route.fulfill({
      json: {
        valid: true,
        reasons: [],
        pairs: [
          {
            index: 0,
            valid: true,
            reasons: [],
            tifCountExpected: 100,
            xyzShapeExpected: [1024, 768, 100],
            primary: datasetItem("/raw"),
            secondary: datasetItem("/processed"),
            datasets: [],
          },
        ],
      },
    }),
  );
  await page.route("**/api/jobs/denoise/inspect-checkpoint", (route) =>
    route.fulfill({ json: { path: "/runs/b/base/last.pt", kind: "base", dimension: "2d", sigmaMax: null } }),
  );
  const startRequests: Array<Record<string, unknown>> = [];
  await page.route("**/api/jobs/denoise/start?queue=true", (route) => {
    startRequests.push(route.request().postDataJSON());
    return route.fulfill({ json: { jobId: "denoise-1" } });
  });

  await page.goto("/denoise");
  const workflow = page.locator('main > [aria-hidden="false"]');
  for (const [slot, directory] of ["raw/", "processed/"].entries()) {
    await workflow.getByRole("button", { name: "Choose directory" }).nth(slot).click();
    await page.getByRole("button", { name: directory }).click();
    await page.getByRole("button", { name: "Use this directory" }).click();
  }
  await workflow.getByRole("button", { name: "Validate" }).click();
  await workflow.getByRole("radio", { name: "Custom" }).click();
  await workflow.getByRole("textbox", { name: "Checkpoint path" }).fill("/runs/b/base/last.pt");
  await expect(workflow.getByText("2D · base model")).toBeVisible();
  await expect(workflow.getByRole("checkbox", { name: "Enable" })).toBeDisabled();
  await expect(workflow.getByText("This checkpoint is a base model; it has no deblur model.")).toBeVisible();
  await workflow.getByRole("button", { name: "Run", exact: true }).click();
  await expect.poll(() => startRequests.length).toBe(1);
  expect(startRequests[0]).toMatchObject({
    model_source: "saved",
    checkpoint_path: "/runs/b/base/last.pt",
    finetune: true,
    deblur: false,
  });
});

test("denoise with one detector runs inference only", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  await page.route("**/api/align/validate-datasets", (route) =>
    route.fulfill({
      json: {
        valid: true,
        reasons: [],
        pairs: [
          {
            index: 0,
            valid: true,
            reasons: [],
            tifCountExpected: 100,
            xyzShapeExpected: [1024, 768, 100],
            primary: datasetItem("/raw"),
            secondary: null,
            datasets: [],
          },
        ],
      },
    }),
  );
  const startRequests: Array<Record<string, unknown>> = [];
  await page.route("**/api/jobs/denoise/start?queue=true", (route) => {
    startRequests.push(route.request().postDataJSON());
    return route.fulfill({ json: { jobId: "denoise-1" } });
  });

  await page.goto("/denoise");
  const workflow = page.locator('main > [aria-hidden="false"]');
  await workflow.getByRole("button", { name: "Choose directory" }).first().click();
  await page.getByRole("button", { name: "raw/" }).click();
  await page.getByRole("button", { name: "Use this directory" }).click();
  await workflow.getByRole("button", { name: "Validate" }).click();
  await expect(workflow.getByRole("radio", { name: "Fine-tune and inference" })).toBeDisabled();
  await expect(workflow.getByRole("radio", { name: "Inference only" })).toBeChecked();
  await page.screenshot({ path: "test-results/denoise-one-detector-light-wide.png", fullPage: true });
  await workflow.getByRole("button", { name: "Run", exact: true }).click();
  await expect.poll(() => startRequests.length).toBe(1);
  expect(startRequests[0]).toMatchObject({ finetune: false });
  expect((startRequests[0].pairs as Array<Record<string, unknown>>)[0].secondary_dir).toBeNull();
  await expect(workflow.getByRole("status").filter({ hasText: "Denoise job queued." })).toBeVisible();
});

test("pretrain is set apart in the menu and trains from validated sets", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  await page.route("**/api/align/validate-datasets", (route) =>
    route.fulfill({
      json: {
        valid: true,
        reasons: [],
        pairs: [
          {
            index: 0,
            valid: true,
            reasons: [],
            tifCountExpected: 100,
            xyzShapeExpected: [1024, 768, 100],
            primary: datasetItem("/raw"),
            secondary: datasetItem("/processed"),
            datasets: [],
          },
        ],
      },
    }),
  );
  const recipe = (dimension: string) => ({
    base_steps: dimension === "3d" ? 100000 : 20000,
    deblur_steps: dimension === "3d" ? 100000 : 20000,
    learning_rate: 0.0001,
    warmup_steps: 1000,
    base_batch_size: dimension === "3d" ? 8 : 128,
    deblur_batch_size: dimension === "3d" ? 4 : 128,
    patch_shape: dimension === "3d" ? [128, 128, 128] : [1, 256, 256],
    patch_overlap: dimension === "3d" ? [32, 32, 32] : [0, 16, 16],
    save_interval: 1000,
    chs_hidden: 32,
    depth: 3,
    kernel_size: dimension === "3d" ? 3 : 5,
    lambda_anchor: 0,
    lambda_zero_consistency: 0.5,
    sigma_ramp_steps: 5000,
    compile: true,
    mixed_precision: true,
  });
  await page.route("**/api/jobs/pretrain/defaults?*", (route) =>
    route.fulfill({ json: recipe(new URL(route.request().url()).searchParams.get("dimension") ?? "3d") }),
  );
  await page.route("**/api/jobs/denoise/inspect-checkpoint", (route) =>
    route.fulfill({ json: { path: "/models/base/last.pt", kind: "base", dimension: "3d", sigmaMax: null } }),
  );
  const startRequests: Array<Record<string, unknown>> = [];
  await page.route("**/api/jobs/pretrain/start?queue=true", (route) => {
    startRequests.push(route.request().postDataJSON());
    return route.fulfill({ json: { jobId: "pretrain-1", runDir: "/pretrained_3d" } });
  });

  await page.goto("/");
  const primaryNav = page.getByRole("navigation", { name: "Primary" });
  // Pretrain comes last, after a divider.
  await expect(primaryNav.locator(':scope > span[aria-hidden="true"]')).toHaveCount(1);
  await expect(primaryNav.getByRole("link").last()).toHaveText("Pretrain");
  await primaryNav.getByRole("link", { name: "Pretrain" }).click();

  const workflow = page.locator('main > [aria-hidden="false"]');
  await expect(workflow.getByRole("heading", { name: "Training sets" })).toBeVisible();
  await expect(workflow.getByRole("heading", { name: "Validation sets (optional)" })).toBeVisible();
  for (const [slot, directory] of ["raw/", "processed/"].entries()) {
    await workflow.getByRole("button", { name: "Choose directory" }).nth(slot).click();
    await page.getByRole("button", { name: directory }).click();
    await page.getByRole("button", { name: "Use this directory" }).click();
  }
  await workflow.getByRole("button", { name: "Validate" }).click();
  await expect(workflow.getByRole("heading", { name: "Pretraining workflow", exact: true })).toBeVisible();
  // The validated sets start collapsed.
  await expect(workflow.getByRole("button", { name: "Expand" })).toBeVisible();

  const baseSteps = workflow.getByRole("spinbutton", { name: "Base steps" });
  const deblurSteps = workflow.getByRole("spinbutton", { name: "Deblur steps" });
  // sigma_max per axis (Z, Y, X for 3D).
  const sigma = workflow.getByRole("spinbutton", { name: "Deblur sigma_max Z (px)" });
  const fillSigma = async (values: string[]) => {
    for (const [idx, axis] of ["Z", "Y", "X"].slice(3 - values.length).entries()) {
      await workflow.getByRole("spinbutton", { name: `Deblur sigma_max ${axis} (px)` }).fill(values[idx]);
    }
  };
  const run = workflow.getByRole("button", { name: "Run", exact: true });
  await expect(baseSteps).toHaveValue("100000");
  await expect(deblurSteps).toHaveValue("100000");
  // sigma_max has no default: Run asks for it.
  await expect(sigma).toHaveValue("");
  await run.click();
  await expect(workflow.getByRole("alert").filter({ hasText: /^Set the deblur sigma_max/ })).toBeVisible();
  await fillSigma(["2", "6", "6"]);

  await workflow.getByRole("radio", { name: "2D" }).click();
  await expect(baseSteps).toHaveValue("20000");
  // Deblur starts off for 2D; turning it on shows the warning next to it.
  const deblurBox = workflow.getByRole("checkbox", { name: "Deblur" });
  const warning = workflow.getByText(
    "2D deblur models have not given good results in our tests. Train one at your own risk.",
  );
  await expect(deblurBox).not.toBeChecked();
  await expect(warning).toHaveCount(0);
  await deblurBox.check();
  await expect(warning).toBeVisible();
  await workflow.getByText("Advanced options", { exact: true }).click();
  await page.screenshot({ path: "test-results/pretrain-advanced-light-wide.png", fullPage: true });
  await workflow.getByRole("radio", { name: "3D" }).click();
  await expect(baseSteps).toHaveValue("100000");
  await expect(deblurBox).toBeChecked();
  // Changing the dimension empties sigma_max: it has one value per axis of the model.
  await expect(sigma).toHaveValue("");
  await fillSigma(["2", "6", "6"]);

  // Deblur alone trains on an existing base model.
  await workflow.getByRole("checkbox", { name: "Base" }).uncheck();
  await run.click();
  await expect(
    workflow.getByRole("alert").filter({ hasText: "Choose the base model the deblur model is trained on." }),
  ).toBeVisible();
  await workflow.getByRole("textbox", { name: "Base model path" }).fill("/models/base/last.pt");
  await expect(workflow.getByText("3D · base model")).toBeVisible();
  await run.click();
  await expect.poll(() => startRequests.length).toBe(1);
  expect(startRequests[0]).toMatchObject({
    model_name: "pretrained_3d",
    training_sets: [{ primary_dir: "/raw", secondary_dir: "/processed" }],
    validation_sets: [],
    dimension: "3d",
    base: false,
    deblur: true,
    base_checkpoint: "/models/base/last.pt",
    sigma_max: [2, 6, 6],
    deblur_steps: 100000,
    gpu_indices: [0, 1],
  });
});

test("align defaults outputs beside the inputs and queues one job per set", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop", "Desktop workflow coverage");
  const validated: unknown[] = [];
  await page.route("**/api/align/validate-datasets", (route) => {
    validated.push(route.request().postDataJSON());
    return route.fulfill({
      json: {
        valid: true,
        reasons: [],
        pairs: [1, 2].map((set) => ({
          index: set - 1,
          valid: true,
          reasons: [],
          tifCountExpected: 100,
          xyzShapeExpected: [1024, 768, 100],
          primary: datasetItem(`/data/run/cell0${set}/InLens`),
          secondary: datasetItem(`/data/run/cell0${set}/ESB`),
          datasets: [],
        })),
      },
    });
  });
  const startRequests: unknown[] = [];
  await page.route("**/api/jobs/align/start?queue=true", (route) => {
    startRequests.push(route.request().postDataJSON());
    return route.fulfill({ json: { jobId: "align-1", jobIds: ["align-1", "align-2"] } });
  });

  await page.goto("/align");
  const workflow = page.locator('main > [aria-hidden="false"]');
  await workflow.getByRole("button", { name: "Add detector set" }).click();
  for (const [slot, directory] of ["raw/", "processed/", "raw/", "processed/"].entries()) {
    await workflow.getByRole("button", { name: "Choose directory" }).nth(slot).click();
    await page.getByRole("button", { name: directory }).click();
    await page.getByRole("button", { name: "Use this directory" }).click();
  }

  await workflow.getByRole("button", { name: "Validate" }).click();
  expect(validated).toHaveLength(1);
  await expect(workflow.getByText("/data/run", { exact: true })).toBeVisible();
  await workflow.getByText("Advanced options", { exact: true }).click();
  await page.screenshot({ path: "test-results/align-full-light-wide.png", fullPage: true });
  await workflow.getByRole("button", { name: "Align", exact: true }).click();
  await expect(workflow.getByText("2 Align jobs queued, one per detector set.")).toBeVisible();
  expect(startRequests[0]).toMatchObject({ save_dir: "/data/run", options: { xy_nm: 1 } });
});
