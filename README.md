# FastFIB

FastFIB processes FIB-SEM volumes: it prepares the image stacks, aligns the
slices, denoises and deblurs them with self-supervised neural networks, and
shows the result in [Neuroglancer](https://github.com/google/neuroglancer).
It runs on a Linux computer with an NVIDIA GPU, in the web browser or from the
command line. It is developed by the
[Kirchhausen lab](https://github.com/kirchhausenlab).

## Requirements

- Linux on a 64-bit Intel/AMD computer (Ubuntu 20.04 or newer works)
- An NVIDIA GPU with NVIDIA driver 525 or newer
- About 12 GB of free disk space
- An internet connection to install and update (not to run)

## Install

There are two ways. The app is the simple one; installing from source also
gives you the command line.

### The app

Open a terminal, paste this line and press Enter:

```bash
wget -nv -O- https://github.com/kirchhausenlab/fastfib/releases/latest/download/install.sh | bash
```

It needs no `sudo`. It installs FastFIB and the trained models into
`~/.local/share/fastfib` and adds a FastFIB icon to the desktop, the dock and
the applications menu. The [install page](https://kirchhausenlab.github.io/fastfib/)
shows every step with pictures.

Start FastFIB from its icon. A small terminal window opens and FastFIB appears
in the web browser; closing that window stops FastFIB and its running jobs.
When a new version exists, FastFIB offers it at start.

| Command | What it does |
| --- | --- |
| `~/.local/bin/fastfib` | Starts FastFIB, as the icon does |
| `~/.local/bin/fastfib update` | Installs the newest version |
| `~/.local/bin/fastfib version` | Prints the installed version |
| `~/.local/bin/fastfib uninstall` | Removes FastFIB; your images and results are kept |

### From source

You need [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/);
uv installs Python and every Python package for you.

```bash
git clone https://github.com/kirchhausenlab/fastfib.git
cd fastfib
uv sync
packaging/fetch-models.sh
```

`uv sync` creates the environment in `.venv/`. `packaging/fetch-models.sh`
downloads the trained models (about 0.9 GB) into `fastfib/models/`. All
commands below are run from this `fastfib` folder.

The command line is now ready. To also use FastFIB in the browser from this
copy, build the web interface once (this needs [Node.js](https://nodejs.org/)
with npm):

```bash
npm --prefix apps/web ci
npm --prefix apps/web run build
```

## Your data

A volume is a folder of TIFF files, one file per slice, all of the same size.
The slices are read in the natural order of their names (`slice_9.tif` before
`slice_10.tif`). A microscope with two detectors (InLens and ESB) gives two
such folders with the same number of slices.

Align reads 8-bit and 16-bit images. Denoise reads 8-bit images in which the
value 255 marks pixels without data; the Preprocess page writes volumes in that
form from 8-bit, 16-bit or 32-bit float images.

FastFIB only deletes folders that it wrote itself. When you ask it to overwrite
a result, it first checks that the folder is its own.

## Use FastFIB in the browser

With the app, click the icon. From source, start the server:

```bash
uv run fastfib-server
```

and open <http://localhost:8000>. Choose a step in the top menu:

| Page | What it does |
| --- | --- |
| Preprocess | Shows the slices, lets you select a region, and saves it with the changes you choose (resize, bit depth, inverted contrast) |
| Align | Aligns the slices of one stack, or of two paired detector stacks |
| Denoise | Denoises and deblurs a volume with a bundled model or one of your own, fine-tuned on that volume first if you wish |
| Neuroglancer | Converts volumes for Neuroglancer, keeps them in a library and opens them in the viewer |
| Pretrain | Trains a new model from scratch; most data only needs Denoise |

The folders you choose in the pages are folders of the computer that runs
FastFIB. Running jobs and their progress are listed in the Activity panel.

**FastFIB on another computer.** The server only answers the computer it runs
on. To use a FastFIB that runs on a remote workstation, open an SSH tunnel from
your own computer and then open <http://localhost:8000> there:

```bash
ssh -L 8000:127.0.0.1:8000 you@workstation
```

The server can also listen on the network (`--host 0.0.0.0`), but whoever can
open FastFIB can read, write and delete the files of the account that runs it.
Read [access from other computers](apps/server/README.md#access-from-other-computers)
before you do that.

## Use FastFIB from the command line

This needs the install from source. Every command is run from the `fastfib`
folder with `uv run` in front, and prints its options with `--help`.

| Command | What it does |
| --- | --- |
| `uv run fastfib align -- ...` | Aligns one stack or two paired stacks |
| `uv run fastfib preprocess -- ...` | Prepares volumes for training, fine-tuning or denoising |
| `uv run fastfib finetune -- ...` | Fine-tunes a model on your volume |
| `uv run fastfib inference -- ...` | Denoises a volume with a model |
| `uv run fastfib train -- ...`, `train-deblur` | Train a new model from scratch |
| `uv run fastfib-neuroglancer-convert ...` | Converts a volume for Neuroglancer |
| `uv run fastfib-server` | Starts the browser interface |

The `fastfib` commands pass everything after `--` to the step they run.

### Align

```bash
uv run fastfib align -- \
  --primary /data/acquisition/InLens \
  --secondary /data/acquisition/ESB \
  --output /data/acquisition-aligned \
  --xy-nm 5
```

`--primary` and `--secondary` are the two detector folders (leave out
`--secondary` for a single stack), `--output` is a new folder for the result,
and `--xy-nm` is the pixel size in nanometres. If the slices are not as thick
as the pixels are wide, also give `--z-nm`. A stopped run continues with
`--resume`. All options:

```bash
uv run fastfib align -- --help
```

The method and its output files are described in
[paired alignment](docs/methods/paired-alignment.md).

### Denoise

Denoising is driven by one settings file. Copy the template for your kind of
model (`config_finetune_2d.yaml` or `config_finetune_3d.yaml`):

```bash
cp fastfib/config/config_finetune_3d.yaml my-volume.yaml
```

Open `my-volume.yaml` in a text editor and set these values:

| Setting | Value |
| --- | --- |
| `exp_dir` | A new folder for this run; everything is written inside it |
| `data.train_load_dir_list` | Your volume, as `[["/data/aligned/InLens", "/data/aligned/ESB"]]` |
| `finetune.baseline_base_ckpt` | The base model to start from, for example `fastfib/models/3d/5nm-se-bse/base/last.pt` |
| `finetune.baseline_deblur_ckpt` | Its deblur model, `fastfib/models/3d/5nm-se-bse/deblur/last.pt` |
| `inference.dataset_dir` | `"${exp_dir}/dataset/train"`, to denoise the volume you fine-tuned on |
| `inference.sigma` | Deblur strength per axis; `[0, 0, 0]` denoises without deblurring |

The bundled models are in `fastfib/models/<2d|3d>/<1nm|5nm>-<se-bse|bse-se>/`:
choose the pixel size closest to your data. Then run the three steps:

```bash
uv run fastfib preprocess -- --config my-volume.yaml
uv run fastfib finetune -- --config my-volume.yaml
uv run fastfib inference -- --config my-volume.yaml
```

The denoised slices are written, with the names of the input slices, to
`<exp_dir>/inference/test/0/output/`; `inference.inference_dir` in the file
chooses another place.
A setting can also be given on the command line, without editing the file:

```bash
uv run fastfib inference -- --config my-volume.yaml '--inference.sigma=[1,1,1]'
```

More about the settings file, and training a model from scratch, is in the
[processing and training guide](fastfib/README.md) and the
[training reference](docs/reference/training.md).

### Convert for Neuroglancer

```bash
uv run fastfib-neuroglancer-convert \
  --dataset-name "My volume" --output-slug my-volume \
  --voxel-size 5,5,5 \
  --layer inlens:image:/data/denoised/InLens \
  --library-root /data/neuroglancer
```

`--voxel-size` is x,y,z in nanometres; `--layer` is a name, the kind (`image`
or `segmentation`) and the folder of TIFFs, and can be repeated. The converted
volume appears in the Neuroglancer page of a FastFIB that uses the same
library. Details are in the [Neuroglancer reference](docs/reference/neuroglancer.md).

## More documentation

- [Documentation index](docs/README.md): how FastFIB is built, the methods, and reference pages
- [Processing and training](fastfib/README.md): the settings files and training commands
- [Server](apps/server/README.md): server settings and network access
- [Linux installer](packaging/linux/README.md): what an install contains, updates and releases
- [Development](docs/development.md): working on FastFIB itself, tests and checks
- [Analysis tools](analysis/README.md): separate research tools, not part of the app

## License

FastFIB is released under the [MIT License](LICENSE). Code and artwork taken
from other projects are listed, with their licences, in the
[third-party notices](THIRD_PARTY_NOTICES.md).
