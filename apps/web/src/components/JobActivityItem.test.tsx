import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type {
  AlignJobSummary,
  DenoiseJobSummary,
  NeuroglancerConvertJobSummary,
  PretrainJobSummary,
} from "../api/jobs";
import JobActivityItem from "./JobActivityItem";

describe("Neuroglancer job progress", () => {
  it("displays the backend ETA and byte-weighted work", () => {
    const now = Date.now();
    const job: NeuroglancerConvertJobSummary = {
      jobId: "ng-1",
      type: "neuroglancer-convert",
      status: "running",
      createdAtMs: now - 10_000,
      startedAtMs: now - 10_000,
      finishedAtMs: null,
      processed: 256 * 1024 * 1024,
      total: 2 * 1024 * 1024 * 1024,
      error: null,
      current: "raw: level 1",
      etaSeconds: 65,
      phase: "pyramid",
      datasetId: "dataset",
      displayName: "Dataset",
      libraryRoot: "/data/library",
      outputDir: "/data/library/dataset",
      includeTiffs: false,
      layers: [
        { name: "raw", kind: "image", source_dir: "/data/raw", offset_xyz: [0, 0, 0], color: null },
        { name: "labels", kind: "segmentation", source_dir: "/data/labels", offset_xyz: [5, 6, 1], color: "#f28c28" },
      ],
      boxes: [{ name: "crop", offset_xyz: [5, 6, 1], size_xyz: [10, 20, 3] }],
    };

    const { container } = render(
      <JobActivityItem job={job} nowMs={Date.now()} queuePosition={null} onStop={vi.fn()} onRemove={vi.fn()} />,
    );

    expect(screen.getAllByText(/256\.0 MiB \/ 2\.0 GiB/)).not.toHaveLength(0);
    expect(screen.getByText(/~1:05/)).toBeInTheDocument();
    const details = container.querySelector("details pre")?.textContent ?? "";
    expect(details).toContain("segmentation labels: /data/labels at X, Y, Z 5, 6, 1, color #f28c28");
    expect(details).toContain("box crop: XYZ 10 x 20 x 3 at X, Y, Z 5, 6, 1");
  });
});

describe("staged job progress", () => {
  const now = Date.now();
  const base: AlignJobSummary = {
    jobId: "align-1",
    type: "align",
    status: "running",
    createdAtMs: now - 60_000,
    startedAtMs: now - 60_000,
    finishedAtMs: null,
    processed: 0,
    total: 1,
    error: null,
    current: "Aligning set 2/3",
    saveDir: "/data",
    options: {
      xy_nm: 1,
      z_nm: null,
      fine_fit: null,
      even: true,
      compress: false,
      output_bits: "keep",
      window_quantiles: [0.0001, 0.9999],
      align_with: "both",
      deformations: true,
      multi_separation: true,
      band_correction: true,
      remove_lean: false,
      keep_clipped: false,
      gpu_indices: null,
      settings: {},
    },
    warnings: {},
    pairs: [],
    overwrite: false,
    batchIndex: 2,
    batchSize: 3,
    logTail: [],
    fraction: 0.425,
    step: "fit 412/928",
    etaSeconds: 81,
    stageEtaSeconds: 81,
  };

  it("shows the weighted fraction, the current step and the job ETA", () => {
    render(<JobActivityItem job={base} nowMs={Date.now()} queuePosition={null} onStop={vi.fn()} onRemove={vi.fn()} />);
    expect(screen.getByText("Align · set 2/3")).toBeInTheDocument();
    expect(screen.getByText(/42% · .* · ~1:21 left/)).toBeInTheDocument();
    expect(screen.getAllByText("Aligning set 2/3 · fit 412/928")).not.toHaveLength(0);
    expect(screen.getByRole("progressbar", { name: "Align · set 2/3 progress" })).toHaveAttribute(
      "aria-valuenow",
      "425",
    );
  });

  it("falls back to the stage ETA while the whole job cannot be estimated", () => {
    render(
      <JobActivityItem
        job={{ ...base, etaSeconds: null, stageEtaSeconds: 30 }}
        nowMs={Date.now()}
        queuePosition={null}
        onStop={vi.fn()}
        onRemove={vi.fn()}
      />,
    );
    expect(screen.getByText(/~0:30 left in this stage/)).toBeInTheDocument();
  });

  it("measures the running time against the server's clock, not the browser's", () => {
    // The server started the job at its 12:00:00 and listed it at 12:01:05; this browser's clock
    // is hours away from the server's.
    const serverStart = 1_800_000_000_000;
    render(
      <JobActivityItem
        job={{ ...base, createdAtMs: serverStart, startedAtMs: serverStart, etaSeconds: null, stageEtaSeconds: null }}
        nowMs={serverStart + 65_000}
        queuePosition={null}
        onStop={vi.fn()}
        onRemove={vi.fn()}
      />,
    );
    expect(screen.getByText(/· 1:05$/)).toBeInTheDocument();
  });

  it("lists the warnings of a finished alignment without failing it", () => {
    render(
      <JobActivityItem
        job={{
          ...base,
          status: "completed",
          warnings: {
            unresolved_rigid: 2,
            fine_fit_failed: 1,
            row_errors_recomputed_on_cpu: 4,
            lowest_error_failed: 5,
            two_away_check_skipped: 6,
          },
        }}
        nowMs={Date.now()}
        queuePosition={null}
        onStop={vi.fn()}
        onRemove={vi.fn()}
      />,
    );
    expect(screen.getByText("completed")).toBeInTheDocument();
    expect(screen.getByText(/Finished with warnings/)).toBeInTheDocument();
    expect(screen.getByText("Slice pairs not matched (left unshifted): 2")).toBeInTheDocument();
    expect(screen.getByText("Fine fits failed: 1")).toBeInTheDocument();
    // Every warning the alignment can report has its own wording; none shows as a raw name.
    expect(screen.getByText(/^Error measurements redone on the CPU .*: 4$/)).toBeInTheDocument();
    expect(screen.getByText(/^Matches left at their first estimate .*: 5$/)).toBeInTheDocument();
    expect(screen.getByText("Corrected slices not checked against the slices two away: 6")).toBeInTheDocument();
    expect(screen.queryByText(/row errors|lowest error|two away check/)).not.toBeInTheDocument();
  });

  it("shows no warning note for a clean alignment", () => {
    render(<JobActivityItem job={base} nowMs={Date.now()} queuePosition={null} onStop={vi.fn()} onRemove={vi.fn()} />);
    expect(screen.queryByText(/Finished with warnings/)).not.toBeInTheDocument();
  });
});

describe("Pretrain job", () => {
  const job: PretrainJobSummary = {
    jobId: "pretrain-1",
    type: "pretrain",
    status: "failed",
    createdAtMs: Date.now() - 60_000,
    startedAtMs: Date.now() - 60_000,
    finishedAtMs: Date.now(),
    processed: 1,
    total: 3,
    error: "Base training failed",
    current: null,
    saveDir: "/data",
    modelName: "pretrained_3d",
    runDir: "/data/pretrained_3d",
    dimension: "3d",
    base: true,
    deblur: true,
    baseCheckpoint: null,
    sigmaMax: [6, 6, 6],
    settings: { base_steps: 100000, deblur_steps: 100000 },
    trainingSets: [{ primary_dir: "/a", secondary_dir: "/b" }],
    validationSets: [],
    gpuIndices: [0, 1],
    finalCheckpointPath: "/data/pretrained_3d/train_deblur/last.pt",
    resumed: false,
    logTail: [],
    fraction: 0.02,
    step: null,
    etaSeconds: null,
    stageEtaSeconds: null,
  };

  it("lists what is trained and resumes a failed job", async () => {
    const onResume = vi.fn(() => Promise.resolve());
    render(
      <JobActivityItem
        job={job}
        nowMs={Date.now()}
        queuePosition={null}
        onStop={vi.fn()}
        onRemove={vi.fn()}
        onResume={onResume}
      />,
    );
    expect(screen.getByText("Pretrain")).toBeInTheDocument();
    const details = screen.getByText(/Model folder: \/data\/pretrained_3d/);
    expect(details.textContent).toContain("Stages: base and deblur");
    expect(details.textContent).toContain("Deblur sigma_max: Z 6, Y 6, X 6 px");
    expect(details.textContent).toContain("Steps: base 100000, deblur 100000");
    expect(details.textContent).toContain("Sets: 1 training, 0 validation");
    expect(details.textContent).toContain("Model file: /data/pretrained_3d/train_deblur/last.pt");
    await userEvent.click(screen.getByRole("button", { name: "Resume" }));
    expect(onResume).toHaveBeenCalledOnce();
  });

  it("offers Resume only for a stopped or failed job", () => {
    const { rerender } = render(
      <JobActivityItem
        job={{ ...job, status: "completed", error: null }}
        nowMs={Date.now()}
        queuePosition={null}
        onStop={vi.fn()}
        onRemove={vi.fn()}
        onResume={vi.fn()}
      />,
    );
    expect(screen.queryByRole("button", { name: "Resume" })).not.toBeInTheDocument();
    rerender(
      <JobActivityItem
        job={{ ...job, status: "halted", error: null, resumed: true, base: false, baseCheckpoint: "/m/base.pt" }}
        nowMs={Date.now()}
        queuePosition={null}
        onStop={vi.fn()}
        onRemove={vi.fn()}
        onResume={vi.fn()}
      />,
    );
    expect(screen.getByRole("button", { name: "Resume" })).toBeInTheDocument();
    const details = screen.getByText(/Model folder:/);
    expect(details.textContent).toContain("Resumed from the last saved steps");
    expect(details.textContent).toContain("Stages: deblur on /m/base.pt");
  });

  it("disables Close while Resume is in-flight", async () => {
    let finishResume: () => void = () => undefined;
    const onResume = vi.fn(
      () =>
        new Promise<void>((resolve) => {
          finishResume = resolve;
        }),
    );
    const onRemove = vi.fn(() => Promise.resolve());
    render(
      <JobActivityItem
        job={job}
        nowMs={Date.now()}
        queuePosition={null}
        onStop={vi.fn()}
        onRemove={onRemove}
        onResume={onResume}
      />,
    );

    await userEvent.click(screen.getByRole("button", { name: "Resume" }));
    expect(screen.getByRole("button", { name: "Close" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Resume" })).toBeDisabled();
    finishResume();
  });
});

describe("denoise job", () => {
  const job: DenoiseJobSummary = {
    jobId: "denoise-1",
    type: "denoise",
    status: "completed",
    createdAtMs: 0,
    startedAtMs: 0,
    finishedAtMs: 1000,
    processed: 3,
    total: 3,
    error: null,
    current: null,
    saveDir: "/data",
    workDir: "/data/fastfib/a_denoised/denoise",
    configPath: "/data/fastfib/a_denoised/denoise/denoise_config.yaml",
    manifestPath: "/data/fastfib/a_denoised/denoise/manifest.yaml",
    pairs: [],
    dimension: "3d",
    modelName: "3D 5 nm SE → BSE",
    modelSource: "bundled",
    checkpointPath: "",
    checkpointMetadata: {},
    finalCheckpointPath: "/data/fastfib/a_denoised/denoise/finetune/deblur/last.pt",
    finetune: true,
    deblur: true,
    gpuIndices: [0],
    useCompile: true,
    baseFinetuneBatchSize: 8,
    baseFinetuneIterations: 5000,
    deblurFinetuneBatchSize: 4,
    deblurFinetuneIterations: 5000,
    inferenceBatchSize: 8,
    inferenceQuantiles: [0.01, 0.98],
    sigmaMax: [2, 2, 2],
    deblurStrength: [2, 2, 2],
    outputBits: 8,
    compress: false,
    deleteDataset: true,
    datasetDeleted: false,
    warnings: ["The prepared data /data/fastfib/a_denoised/denoise/dataset could not be deleted: busy"],
    overwrite: false,
    logTail: [],
    fraction: 1,
    step: null,
    etaSeconds: null,
    stageEtaSeconds: null,
  };

  it("lists warnings of a finished job without failing it", () => {
    render(<JobActivityItem job={job} nowMs={1000} queuePosition={null} onStop={vi.fn()} onRemove={vi.fn()} />);
    expect(screen.getByText(/could not be deleted: busy/)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
