# Training and checkpoints

This is the current software reference for base training, deblur training,
fine-tuning, and inference. See the [FastFIB README](../../fastfib/README.md) for
commands and config locations.

## Stages and configuration

| Stage | Configuration | Trainable state |
| --- | --- | --- |
| Base training (`train`) | `train`, optimizer under `train.optim` | Base denoiser only |
| Deblur training (`train-deblur`) | `train_deblur`, optimizer under `train_deblur.optim` | Deblur decoder; base checkpoint stays frozen |
| Fine-tuning (`finetune`) | `finetune.base` then `finetune.deblur`, each with its own `optim` | Separate sequential adaptation stages |
| Inference (`inference`) | `inference` | None |

`model_ndim` is 2 or 3. Detector order is selected by the owning training/fine-tune
stage and inference configuration. Use the packaged
[defaults](../../fastfib/src/fastfib/config/config_default.yaml) and
[config validation](../../fastfib/src/fastfib/utils/utils.py) for accepted
fields and defaults rather than copying a historical plan's YAML. Validation
refuses any key it does not know, section by section, so a misspelt or removed
setting fails instead of being ignored. Counts (`batch_size`, `print_freq`,
`save_freq`, `num_workers`, worker counts) must be integers and
`mixed_precision` a boolean; `optim.optim` is `adamw` or `muon`, and
`fused_adamw` applies to AdamW only. `non_interactive: true` (the packaged
defaults and templates) never prompts: an existing run folder is replaced, or
kept when the run resumes; otherwise the command asks, and declining stops it
with an error. Either way a folder is replaced only when an earlier FastFIB
command created it (it holds a `.fastfib-output` marker) and none of the run's
inputs (data folders, starting checkpoints) lies inside it; any other
non-empty folder stops the run with the reason. The compile cache
(`megacache_dir`) follows the same rule with its own signature file.

`optim.base_lr` is a base rate. The rate the optimizer applies at the peak of
the schedule is `base_lr × processes × batch_size / 256`, where `batch_size`
is per process (one process per GPU): the rate follows the total batch size,
relative to 256 samples.

Training reads streaming WebDataset shards. `data.samples_per_shard` controls
preprocessing shard size, and the owning stage's `val_freq` controls validation
frequency when validation is enabled. Training uses resampled, step-based loading.

## Model ownership

`BaseDenoiser` wraps `BaseUNetPath`; `DeblurModel` wraps `DirectDeblurDecoder`
and the blur operation. They are separate model objects:

```text
x -> base denoiser -> y0 + decoder guide features
                         |
                detached guide features + sigma -> deblur decoder -> y_deblur
```

The deblur decoder predicts the final output from guide features, with input
statistics supplied as needed by the model. It does not take `y0` as an input
or add a predicted residual to `y0`.

Base training has no deblur model, sigma sampling, or deblur loss. Deblur
training loads `train_deblur.base_ckpt`, normally `${train.train_dir}/last.pt`,
into an evaluation-mode base model with gradients disabled. Only deblur
parameters enter its optimizer and distributed gradient synchronization.

`train.compile` controls base training. `train_deblur.compile` controls the
independently compiled frozen base and trainable deblur modules during deblur
training. `inference.compile` controls inference compilation.

## Objectives and sigma

Let `P(a, b, mask)` denote the valid-voxel normalized masked photometric loss.
Base training minimizes `P(y0, target, mask)`. Deblur training sums:

```text
n2n    = P(blur(y_deblur, sigma), target, mask)
anchor = lambda_anchor * P(blur(y_deblur, sigma), y0, mask)
zero   = lambda_zero_consistency * P(y_deblur_at_zero_sigma, y0, mask)
```

The anchor and zero terms are included only when their respective weights are
positive. Both compare against the frozen base prediction. The anchor constrains
the reblurred prediction; zero consistency uses a separate zero-sigma forward
pass. Their values belong to the owning deblur configuration section. Validation
currently supplies `lambda_anchor=1.0` when omitted, while fine-tune templates
can override it.

Sigma is sampled per example and spatial axis, in voxel units:

```text
scale = 1 if sigma_ramp_steps <= 0 else min((step + 1) / sigma_ramp_steps, 1)
sigma = uniform(0, 1) * scale * sigma_max
```

Deblur training and validation use the same current-step ramp. Zero consistency
can contribute from step zero; there is no separate warmup phase for that term.

## Checkpoint and inference behavior

A base checkpoint contains a base-only `model` state dict. A self-contained
deblur checkpoint has `checkpoint_type: fastfib_deblur_v1`, `base_model`,
`deblur_model` and `step`, plus optimizer/scaler state when saved for training.
It does not record where its base model came from. Checkpoints hold tensors and
plain values only and are loaded with `torch.load(weights_only=True)`, so a file
that needs to run code to load is refused. A checkpoint is written under a
temporary name and renamed, `last.pt` included: a save that is interrupted
leaves the previous file, never a partial one.

Every checkpoint also carries its **model record** (`fastfib_record`,
[record.py](../../fastfib/src/fastfib/models/record.py)): the kind (`base` or
`deblur`), `model_ndim`, the network (the fields of the `model` section) and,
for a deblur model, `sigma_max`. Nothing about the model's history is recorded.
The record is the only source of these values:

- Only creating a model decides them: `train` takes the network from the
  config's `model` section, and `train-deblur` takes `sigma_max` from
  `train_deblur.sigma_max` (its network is the base checkpoint's).
- Every stage that uses an existing model (inference, fine-tuning, deblur
  training on a base) builds the network and takes `sigma_max` from the record
  of the checkpoint it starts from; a `model` section in its config is not read,
  and `finetune.deblur.sigma_max` is refused as an unknown key. A resumed run
  must be the model its own checkpoint records, and a `load_ckpt` that does not
  exist is an error (a run never silently starts over).
- The run's `model_ndim` (the data's 2D/3D) must equal the record's, and
  `inference.sigma` must not exceed the record's `sigma_max`.
- A checkpoint without a record is refused.

| Inference request | Required checkpoint and behavior |
| --- | --- |
| All sigma components zero | A base checkpoint or the embedded base state of a deblur checkpoint; returns the base prediction |
| Any sigma component nonzero | A self-contained deblur checkpoint; runs its frozen base and deblur decoder |

The training default points inference at `${train_deblur.train_dir}/last.pt`.
Override `inference.load_ckpt` and use zero sigma for inference immediately after
base training. Fine-tune configs choose their stage output checkpoints explicitly.

Inference writes its config (`config.yaml`), log (`runtime.log`) and temporary
files to `inference.inference_dir`. The output planes go to
`inference.output_dir` when it is set, otherwise to `<inference_dir>/output`.

`inference.quantiles` sets the output intensity range. Each inference batch
contributes its lower and upper quantile of the valid predictions of its
patches, taken after each patch is multiplied by its blending window. This is
deliberate: network output near a patch border is unreliable, and the weights
scale it down so that it cannot set the window. The lowest lower
and highest upper values over all batches are mapped linearly to 0–254
(`inference.output_bits: 8`, the default) or 0–65534 (`16`), rounded once and
clipped; masked pixels take 255 or 65535. Inference fails when there is no
window. `inference.compress` writes lossless deflate TIFFs. Wide quantiles let a
few outliers set the range and leave few gray levels for the bulk of the data.
The default is `[0.01, 0.98]` for every model. The Denoise page prefills it
under Advanced options, sends the chosen pair with every job, and records it in
the run config and manifest.

Inference blends overlapping patches with a Gaussian window normalised so the
weights of all patches covering a voxel sum to one. A patch normally leaves its
trailing overlap to the next patch; the last patch along each axis has no next
patch, so its window keeps full weight there. Without that, volumes whose size
ends inside an overlap band lost their final slices, rows, or columns to near-zero
weight (flat or faded output).

All ranks add their patches into one shared temporary memmap, which keeps
inference time and disk use at a single volume. The read-add-write on overlapping
regions is serialised with `fcntl` byte-range locks keyed by patch-grid band, so
only patches that actually overlap wait for each other; unlocked, concurrent adds
lose updates and leave patch-sized defects. The lock file lives in `/dev/shm`
on a single node (next to the output otherwise) and is removed after the run.

Preprocessing takes folders of 8-bit (`uint8`) TIFF planes, with 255 marking
masked pixels; it checks every source before writing and refuses any other
type. It leaves fully masked slices out of the normalisation statistics
and fails when every slice is masked. It records each experiment's sample count
(`metadata/sample_count_NNN.json`), which inference requires to report its progress.
The other records of a prepared volume are JSON too (its layout, its
normalisation statistics and each shard sample's position), written with exact
float values; nothing in the prepared data is unpickled. The two detectors of
a pair must have the same number of planes and the same plane shape.
Inference fails on NaN intensity statistics and when a plane cannot be written.
A stage given `CUDA_VISIBLE_DEVICES` fails rather than running on the CPU when
no CUDA device is available, and the Denoise job rejects GPU indices the server
does not have.

## Pretraining from the web app

The Pretrain page trains a new model from scratch. Its template is the packaged
recipe of the chosen 2D/3D (`config_default.yaml`, `config_default_2d.yaml`):
Muon at base learning rate 1e-4 (scaled by GPUs × batch size / 256, see above) with a 1,000-step warmup, saves and validation every
1,000 steps, deblur sigma ramp 5,000, anchor weight 0, zero-consistency 0.5;
3D 100,000 + 100,000 steps with batch sizes 8 and 4, 2D 20,000 + 20,000 steps
with batch size 128, patch 256 × 256 and kernel size 5. A job prepares the data
(`preprocess`), then trains the base model (`train`) and/or the deblur model
(`train-deblur`) in one folder, `<save folder>/<model name>/`, with the job's
config as `pretrain_config.yaml`; the finished model is `train_deblur/last.pt`
(or `train/last.pt`), with its record. Deblur alone trains on an existing base
model file. Validation sets are optional (validation is off without them).
`sigma_max` is required for deblur training and has no default. An existing
model folder is replaced only with consent and only if it holds a Pretrain run.
Patch sizes that the network cannot take (each must be a multiple of
2^depth) are refused when the job is requested. A stopped or failed job can be
resumed: finished steps (`pretrain_progress.json`) are skipped and a stage that
did not finish continues from its last save. The prepared data stays in the
folder after training.

## Distributed checkpoints and resume

Distributed Muon momentum is owned by different ranks at runtime. Every rank
must participate in checkpoint collection; rank zero writes the complete CPU
optimizer state and updates `last.pt`. Checkpoints record optimizer-state format
and save-time world size. Loading retains the Muon state owned by each current
rank, allowing a different world size, including a single process.

## Fine-tune lifecycle

Fine-tuning normally initializes base/deblur weights from pretrained checkpoints
and uses fresh optimizers. The base stage can start from a base checkpoint or
from the base model inside a self-contained deblur checkpoint, so one deblur
file is enough to fine-tune both stages. `load_ckpt` requests resume instead; validation rejects
combining resume and weights-only initialization for the same stage.

Both stages share one distributed process group. The base stage finishes and
releases dataloaders, model, optimizer, scaler, dashboard, and CUDA resources
before constructing the deblur stage. Persistent loader workers are disabled,
and stage teardown runs in `finally` on success or failure. Deblur reloads the
completed base checkpoint; an explicit `finetune.deblur.base_ckpt` overrides
that selection, and a disabled base stage falls back to the baseline base checkpoint.

The run writes `finetune_provenance.yaml` with primitive stage status, checkpoint
paths and the resolved config (the Denoise job's manifest records the Git
revision). It does not retain stage objects for provenance. The process group is cleaned up after the workflow.

## Implementation and verification

- [Training commands](../../fastfib/src/fastfib/commands): `train.py`,
  `train_deblur.py`, and `finetune.py` own the stages; `inference.py` selects the
  checkpoint path. Config validation is command-aware.
- [Models](../../fastfib/src/fastfib/models/models.py) and
  [checkpoint helpers](../../fastfib/src/fastfib/models/utils.py) own model state.
- [Optimizer checkpoint handling](../../fastfib/src/fastfib/optim/checkpoint.py)
  owns distributed consolidation and loading.
- [Tests](../../fastfib/tests) cover frozen-base ownership, losses, sigma ramps,
  zero/nonzero-sigma inference, unit blend weight at volume edges, concurrent
  overlap-locked accumulation, fine-tune teardown, and actual multiprocess Muon
  save/resume across world sizes. Use the [Python test command](../development.md#checks)
  on the affected test files when changing these contracts.
