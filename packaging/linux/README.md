# Linux installer

End users install FastFIB with one pasted command and then start it from an icon.
Linux x86_64 with an NVIDIA GPU and NVIDIA driver 525 or newer is required (FastFIB
uses the CUDA 12.9 build of PyTorch); no `sudo` is used.

```bash
wget -nv -O- https://github.com/kirchhausenlab/fastfib/releases/latest/download/install.sh | bash
```

| File | Role |
| --- | --- |
| [install.sh](install.sh) | Checks the computer, chooses the install folder, downloads a release, builds its environment with uv, tests the GPU, downloads the trained models, adds shortcuts. Also performs updates. |
| [models.sha256](models.sha256) | The trained models a release uses: path under the models URL and SHA-256 of each file |
| [../fetch-models.sh](../fetch-models.sh) | Downloads those models into a development checkout (`fastfib/models/`), with the same checksum checks |
| [fastfib-launcher](fastfib-launcher) | Run by the icon: offers updates, starts the server on localhost with an access token, opens the browser, stops everything when its window closes. |
| [build-release.sh](build-release.sh) | Assembles the release files; run by the [release workflow](../../.github/workflows/release.yml). |
| [site/](../../site/index.html) | User install page, published to <https://kirchhausenlab.github.io/fastfib/> by the [pages workflow](../../.github/workflows/pages.yml) on pushes to `main` that change `site/` |
| [fastfib.svg](fastfib.svg) | App icon: the Noto Emoji microscope (U+1F52C), Apache License 2.0, from [googlefonts/noto-emoji](https://github.com/googlefonts/noto-emoji); see [third-party notices](../../THIRD_PARTY_NOTICES.md). |

## Publishing a release

First run the alignment tests on a machine with a CUDA GPU (the workflow's
machines have none and skip them; see [checks](../../docs/development.md#checks)).
Then push a tag such as `v0.1.0`: a `v` followed by numbers separated by dots,
the only form the installer accepts. The tag is the version: `fastfib --version`
reads it from the release's `VERSION` file. The release workflow runs the [checks](../../.github/workflows/checks.yml)
(Python, web and analysis; nothing is published if one fails), builds the web UI and publishes
`fastfib-<tag>.tar.gz` (committed source at the tag, built `apps/web/dist`, and
`VERSION`), its `.sha256`, `install.sh`, and `VERSION`. Installed copies offer the
new version the next time they start. Each release installs exactly the root
`uv.lock` at its tag (`uv sync --frozen --no-dev`, Python 3.12) except the two
local packages: a `.pth` file puts `fastfib/src` and `apps/server` on the path
instead, because building them with setuptools fails on NFS home folders.

## Install folder

An update goes to the existing install: the one `~/.local/bin/fastfib` links to,
else `~/.local/share/fastfib` when that is an install. A first install asks for the
folder in the terminal, suggesting `~/.local/share/fastfib` (`$XDG_DATA_HOME/fastfib`);
Enter accepts it. The folder typed is the install folder itself, not a parent of it.
Without a terminal the suggested folder is used, and `FASTFIB_HOME=<folder>` before
`bash` skips the question. The installer accepts a folder only when:

- it is missing, empty, or an install: the installer writes `.fastfib-install` into it
  before anything else, so an interrupted first install is picked up again. Uninstalling
  deletes the whole folder, so a folder holding anything else is refused; uninstall
  itself refuses a folder without that file.
- its full path (links resolved) has only letters, digits and `. _ - + @ ,`, since the
  path is written into the wrapper and the desktop entry.
- it has 12 GB free (a first install) and programs can run from it: a disk mounted
  `noexec` is found by running a small test script there, before anything is downloaded.

The folder is made `755` and the installer runs with umask `022`, so only the user can
change the code FastFIB runs. It warns, without refusing, when someone else can rename
things in a folder above the install folder (another owner, or group/world write without
the sticky bit), because they could then swap in other code; inside the home folder only
the folders up to the home folder are checked. A group named after the user counts as
the user's own. One installer runs at a time per install folder (`state/installer.lock`).

## What an install contains

| Path | Contents |
| --- | --- |
| Install folder (`FASTFIB_HOME`; default `~/.local/share/fastfib/`) | `.fastfib-install`, `releases/<tag>/` (source, built UI, `.venv`; its `fastfib/models` links to `models/`), `current` symlink, `models/`, `uv/`, `python/`, `cache/`, `logs/`, `state/`, `bin/fastfib` wrapper |
| `~/.local/share/applications/fastfib.desktop` | App-menu entry. It runs the launcher without a terminal; the launcher opens its own terminal window (status display; closing it stops FastFIB), trying the desktop's terminal and then common ones, and logs attempts to `logs/launcher.log` |
| Desktop folder `fastfib.desktop` | Desktop icon, marked trusted with `gio` for Ubuntu's desktop and Xfce |
| GNOME dock | Pinned on first install only |
| `~/.local/bin/fastfib` | Link to `bin/fastfib`: command for `fastfib update`, `fastfib uninstall`, `fastfib version`, and how a later run of the installer finds the install. A file of that name that is not a link is left alone. |
| `~/FastFIB/neuroglancer/` | Default Neuroglancer library; kept by uninstall. Not created on a Kirchhausen lab machine, where the lab's shared library is the default (see [Neuroglancer](../../docs/reference/neuroglancer.md#configuration-and-cli)) |

About 8 GB per install, plus 0.9 GB of trained models. Only the current release is kept: an update switches to the new
release after it installs and passes its checks, then deletes the others. The uv cache
shares its files with the environment through hard links, so it costs no extra space
and lets an update reuse unchanged packages instead of downloading them again.
An update with under 2 GB free stops before downloading; the installed version is kept.

The launcher runs the server with `FASTFIB_FS_ROOTS=/`: it is reachable only from
this computer and only with the token, and it can read what the user can read.
See the [server configuration](../../apps/server/README.md#configuration).

The launcher starts the server on the port of the previous start when that port
is free (`state/hosts/<computer>/port`), otherwise on a free one that it then remembers. The
browser stores a site's settings per address, port included, so the folder
bookmarks and the theme survive from one start to the next. `state/` and
`logs/` are readable by the user only, and the token is removed from the
addresses in the server log.

An install folder on a network drive (a network home folder, for example) is
shared by every computer that mounts it, and each of them can run its own
FastFIB at the same time. What belongs to one computer's FastFIB is kept per
computer in `state/hosts/<computer>/` (the computer's name from `uname -n`):
its address, port, the lock that makes a second start open the running FastFIB,
and the update note. Server logs are named `logs/fastfib-<computer>-<time>.log`;
`logs/launcher.log` lines carry the computer's name. Every running launcher, and
the server it started, holds `state/running.lock` shared; deleting installed files
needs it exclusively. Old versions are therefore removed only while FastFIB runs
on no other computer (the next start removes them otherwise), and uninstalling
refuses while FastFIB runs anywhere or an installer is at work. Updating is
refused only while FastFIB runs on the same computer: another computer keeps
running its version until it restarts. A server started directly with
`fastfib-server` uses none of these files.

## Trained models

The installer downloads the bundled models from the lab's public S3 bucket
(`https://fastfib-project.s3.amazonaws.com/models/<path>`; each file can be
downloaded by its address, the bucket cannot be listed) into `FASTFIB_HOME/models/`
(`<2d|3d>/<1nm|5nm>-<se-bse|bse-se>/<base|deblur>/last.pt`). They are kept outside
the releases, so an update downloads only files that are missing or whose checksum
differs from the release's [models.sha256](models.sha256); a damaged download fails
the install. The models are checked before the switch to the new version, so a failed
download during an update keeps the current version.

The published files hold the weights and the model record only. A checkpoint
as training saves it also carries the optimizer and scaler state, which only a
resumed training of that run reads; Denoise and fine-tuning start from the
weights. To publish changed models, write their published form into a new
folder, which also checks each copy against its source and writes `SHA256SUMS`:

```bash
uv run python -m fastfib.models.publish <folder of trained models> <new folder>
```

Upload the folder's files over those in the bucket, `SHA256SUMS` included, and
copy `SHA256SUMS` to `models.sha256` in the same commit as any code that needs
the new models. A development checkout fetches the published models with
[`packaging/fetch-models.sh`](../fetch-models.sh).

## Testing changes

`FASTFIB_RELEASES_URL` points both scripts at another release host, and
`FASTFIB_MODELS_URL` the installer at another models host. Serve a folder laid
out as `latest/download/{VERSION,install.sh}` and `download/<tag>/{install.sh,fastfib-<tag>.tar.gz,.sha256}`
with `python3 -m http.server`, then run the installer with a throwaway `HOME` and a
stub `gsettings` on `PATH` so the real desktop and dock are untouched. A stub `uname` that prints another name for `-n`
makes a launcher act as a second computer sharing the install folder.
