# FastFIB processing and training

Use the [install from source](../README.md#from-source). Commands below run from the
repository root in its Python environment. The CLI and scripts use the same
implementations and accept configuration overrides after `--` in the CLI.

## Configuration

For paired InLens/ESB registration, use the standalone
[full-dataset alignment command](../docs/methods/paired-alignment.md).
It takes TIFF directories directly; the training configuration below does not apply.

Start from the packaged [3D default](src/fastfib/config/config_default.yaml) or
[2D default](src/fastfib/config/config_default_2d.yaml): the current pretraining
recipe, which the web Pretrain page also uses. Copy the chosen YAML to an
experiment config and set the values marked `???` (run directory, training
sets, and the deblur `sigma_max`, which has no default: 6 suits 1 nm data and 2
suits 5 nm) and your compute settings before running. Paths in the YAML are relative to the
working directory unless absolute. With no `--config`, commands load the
packaged 3D default.

Web fine-tune templates live in [config/](config/): `config_finetune_2d.yaml`
and `config_finetune_3d.yaml`. They hold how a job runs (patches, batch sizes,
steps, optimizer); the network and `sigma_max` come from the checkpoint's record
([training reference](../docs/reference/training.md#checkpoint-and-inference-behavior)).
The Denoise page fills in their paths; for CLI use, set the values marked `???` (run directory, pretrained checkpoints, data),
and point `inference.dataset_dir` at `${exp_dir}/dataset/train`: the templates
leave the test split empty, and the Denoise page infers on the fine-tune data.

The data are folders of 8-bit (`uint8`) TIFF planes, 255 marking masked
pixels. A config may hold only the keys these files show (unknown keys are
refused). The defaults and templates set `non_interactive: true`, so an
existing run folder is replaced without asking (or kept when the run resumes
from its `load_ckpt`); set it to `false` to be asked. Only a folder that an
earlier FastFIB command created is replaced, and never one that holds an input
of the run: anything else stops the run with the reason. `dashboard: "wandb"`
needs the `wandb` extra (`fastfib[wandb]`).

`model_ndim` selects 2D or 3D. For training stages, objectives, checkpoint
ownership, and inference behavior, see the
[training reference](../docs/reference/training.md).

## Base training and deblur

After preparing `/path/to/experiment.yaml`:

```bash
uv run fastfib preprocess -- --config /path/to/experiment.yaml
uv run fastfib train -- --config /path/to/experiment.yaml
uv run fastfib train-deblur -- --config /path/to/experiment.yaml --train_deblur.base_ckpt=/path/to/base/train/last.pt
uv run fastfib inference -- --config /path/to/experiment.yaml
```

Inference defaults to the deblur checkpoint selected by the config. To run
base-only inference before deblur training, supply a base checkpoint and zero
sigma (two components for a 2D model, three for 3D):

```bash
uv run fastfib inference -- --config /path/to/experiment.yaml --inference.load_ckpt=/path/to/base/train/last.pt '--inference.sigma=[0,0,0]'
```

Overrides accept `--key=value`, `--key value`, or `key=value`:

```bash
uv run fastfib train -- --config /path/to/experiment.yaml --train.batch_size=16 train.optim.base_lr=1e-4
```

## Fine-tuning

Prepare a config from the matching fine-tune template, then preprocess, adapt,
and infer with that config:

```bash
uv run fastfib preprocess -- --config /path/to/finetune.yaml
uv run fastfib finetune -- --config /path/to/finetune.yaml
uv run fastfib inference -- --config /path/to/finetune.yaml
```

## Scripts and analysis

The wrappers in [scripts/](scripts/) also work directly, for example
`uv run python fastfib/scripts/train.py --config /path/to/experiment.yaml`.
Research analysis tools are kept apart from the application in [analysis/](../analysis/README.md).

See [repository checks](../docs/development.md#checks) for the Python test command; target
`fastfib/tests` or a relevant test file.
