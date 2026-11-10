#!/usr/bin/env bash
# Install or update FastFIB for the current user on Linux. No sudo needed.
#
#   wget -nv -O- https://github.com/kirchhausenlab/fastfib/releases/latest/download/install.sh | bash
#
# Environment overrides (all optional):
#   FASTFIB_HOME     install folder (default: ~/.local/share/fastfib)
#   FASTFIB_VERSION  release tag to install (default: the latest release)
#   FASTFIB_RELEASES_URL  where releases are downloaded from (for testing)
#   FASTFIB_MODELS_URL    where trained models are downloaded from (for testing)
#
# The whole script is inside main() so a partly downloaded copy never runs.

main() {
set -euo pipefail

RELEASES_URL="${FASTFIB_RELEASES_URL:-https://github.com/kirchhausenlab/fastfib/releases}"
MODELS_URL="${FASTFIB_MODELS_URL:-https://fastfib-project.s3.amazonaws.com/models}"
UV_VERSION="0.9.17"
UV_SHA256="0114d54f9aafd07516cf1cadfe72afa970f5fd293fbe82dd924b8a7b42c984d8"
PYTHON_VERSION="3.12"
MIN_GLIBC="2.28"
MIN_CUDA_MAJOR=12
NEEDED_GB=12
# An update builds the new version beside the installed one. Unchanged packages are reused from the
# cache through hard links and cost nothing; a new PyTorch needs about 6 GB and, on a disk too full
# for it, fails with the installed version kept. Below this, no update is attempted at all.
UPDATE_NEEDED_GB=2

DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
FASTFIB_HOME="${FASTFIB_HOME:-$DATA_HOME/fastfib}"

unset PYTHONPATH PYTHONHOME VIRTUAL_ENV

say() { printf '%s\n' "$*"; }
step() { printf '\n==> %s\n' "$*"; }
fail() {
    printf '\n*** FastFIB could not be installed ***\n%s\n\n' "$*" >&2
    exit 1
}
ask() {  # ask PROMPT -> answer on stdout; works when the script itself is piped into bash
    local answer=""
    if [ -r /dev/tty ]; then
        read -r -p "$1" answer < /dev/tty || true
    fi
    printf '%s' "$answer"
}

download() {  # download URL FILE
    if command -v curl > /dev/null; then
        curl -fL --retry 3 --progress-bar -o "$2" "$1"
    elif command -v wget > /dev/null; then
        wget -q --show-progress -O "$2" "$1"
    else
        fail "This computer has neither 'curl' nor 'wget', so FastFIB cannot be downloaded."
    fi
}

download_text() {  # download_text URL -> body on stdout
    if command -v curl > /dev/null; then
        curl -fsSL --retry 3 "$1"
    else
        wget -qO- "$1"
    fi
}

# ---------------------------------------------------------------- checks
step "Checking this computer"

[ "$(uname -s)" = "Linux" ] || fail "FastFIB only runs on Linux."
[ "$(uname -m)" = "x86_64" ] || fail "FastFIB needs a standard 64-bit Intel/AMD computer (found: $(uname -m))."
[ "$(id -u)" != "0" ] || fail "Do not run the installer with 'sudo' or as root. Paste the install command again without 'sudo'."

glibc="$(getconf GNU_LIBC_VERSION 2> /dev/null | awk '{print $2}')"
if [ -z "$glibc" ] || [ "$(printf '%s\n%s\n' "$MIN_GLIBC" "$glibc" | sort -V | head -n1)" != "$MIN_GLIBC" ]; then
    fail "This Linux system is too old for FastFIB (needs glibc $MIN_GLIBC or newer, found: ${glibc:-unknown}).
Ubuntu 20.04 or newer works."
fi

command -v nvidia-smi > /dev/null || fail "No NVIDIA graphics driver was found. FastFIB needs an NVIDIA GPU with its driver installed."
if ! gpu_names="$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null)" || [ -z "$gpu_names" ]; then
    fail "The NVIDIA driver is installed but not working. This usually happens after a system update:
restart the computer and run the install command again."
fi
cuda_version="$(nvidia-smi 2> /dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -n1)"
if [ -n "$cuda_version" ] && [ "${cuda_version%%.*}" -lt "$MIN_CUDA_MAJOR" ]; then
    fail "The NVIDIA driver is too old for FastFIB (it supports CUDA $cuda_version; CUDA $MIN_CUDA_MAJOR or newer is needed).
Ask for the NVIDIA driver to be updated."
fi
say "GPU: $(printf '%s\n' "$gpu_names" | sort | uniq -c | awk '{n = $1; $1 = ""; printf "%s%d x%s", sep, n, $0; sep = ", "}')"

# Disk space: offer another folder when the home folder is too full.
free_gb() {  # free GB on the filesystem holding $1 (or its nearest existing parent)
    local dir="$1"
    while [ ! -d "$dir" ]; do dir="$(dirname "$dir")"; done
    df -Pk "$dir" | awk 'NR == 2 {print int($4 / 1048576)}'
}
if [ ! -L "$FASTFIB_HOME/current" ]; then
    while [ "$(free_gb "$FASTFIB_HOME")" -lt "$NEEDED_GB" ]; do
        say ""
        say "There is not enough free space for FastFIB in $FASTFIB_HOME"
        say "(free: $(free_gb "$FASTFIB_HOME") GB, needed: $NEEDED_GB GB)."
        choice="$(ask "Type another folder to install into (for example /data/$USER), or press Enter to cancel: ")"
        [ -n "$choice" ] || fail "Not enough disk space. Free up at least $NEEDED_GB GB and run the install command again."
        case "$choice" in
            "~"*) choice="$HOME${choice#\~}" ;;
        esac
        case "$choice" in
            /*) FASTFIB_HOME="${choice%/}/fastfib" ;;
            *) say "Please type a full folder path starting with '/'." ;;
        esac
    done
fi
mkdir -p "$FASTFIB_HOME" || fail "Cannot create the folder $FASTFIB_HOME"
FASTFIB_HOME="$(cd "$FASTFIB_HOME" && pwd -P)"
case "$FASTFIB_HOME" in
    *[[:space:]]*) fail "The install folder must not contain spaces: $FASTFIB_HOME" ;;
esac
say "Install folder: $FASTFIB_HOME"

# ---------------------------------------------------------------- version
step "Finding the FastFIB version to install"
if [ -n "${FASTFIB_VERSION:-}" ]; then
    version="$FASTFIB_VERSION"
else
    version="$(download_text "$RELEASES_URL/latest/download/VERSION" | tr -d '[:space:]')" \
        || fail "Cannot reach GitHub to find the latest FastFIB version. Check the internet connection and try again."
fi
# The version names a folder that is created and deleted: only "v", digits and dots are accepted.
[[ "$version" =~ ^v[0-9]+(\.[0-9]+)*$ ]] || fail "Unexpected FastFIB version name: '$version'"
say "Version: $version"

release_dir="$FASTFIB_HOME/releases/$version"
first_install=1
[ -L "$FASTFIB_HOME/current" ] && first_install=0

# Tools live inside FASTFIB_HOME, away from anything else on the system.
export UV_CACHE_DIR="$FASTFIB_HOME/cache"
export UV_PYTHON_INSTALL_DIR="$FASTFIB_HOME/python"
export UV_PYTHON_PREFERENCE="only-managed"
export UV_NO_CONFIG=1
uv="$FASTFIB_HOME/uv/uv"

# ---------------------------------------------------------------- install
if [ -f "$release_dir/.installed" ]; then
    say "FastFIB $version is already installed."
else
    if [ "$first_install" = 0 ] && [ "$(free_gb "$FASTFIB_HOME")" -lt "$UPDATE_NEEDED_GB" ]; then
        fail "There is not enough free space to update FastFIB in $FASTFIB_HOME
(free: $(free_gb "$FASTFIB_HOME") GB, needed: $UPDATE_NEEDED_GB GB). The installed version was not changed.
Free up space and update again."
    fi
    tmp="$(mktemp -d "$FASTFIB_HOME/download.XXXXXX")"
    trap 'rm -rf "$tmp"' EXIT

    if [ ! -x "$uv" ] || [ "$("$uv" --version 2> /dev/null | awk '{print $2}')" != "$UV_VERSION" ]; then
        step "Downloading the installer tool (uv $UV_VERSION)"
        download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" "$tmp/uv.tar.gz"
        echo "$UV_SHA256  $tmp/uv.tar.gz" | sha256sum -c --quiet - || fail "The downloaded uv file is damaged. Run the install command again."
        mkdir -p "$FASTFIB_HOME/uv"
        tar -xzf "$tmp/uv.tar.gz" -C "$tmp"
        mv -f "$tmp/uv-x86_64-unknown-linux-gnu/uv" "$uv"
    fi

    step "Downloading FastFIB $version"
    archive="fastfib-$version.tar.gz"
    base_url="$RELEASES_URL/download/$version"
    download "$base_url/$archive" "$tmp/$archive" || fail "Cannot download FastFIB $version. Check the internet connection and try again."
    download "$base_url/$archive.sha256" "$tmp/$archive.sha256" || fail "Cannot download the checksum for FastFIB $version."
    (cd "$tmp" && sha256sum -c --quiet "$archive.sha256") || fail "The downloaded FastFIB file is damaged. Run the install command again."

    # The environment records absolute paths, so it is built in its final folder.
    rm -rf "$release_dir"
    mkdir -p "$release_dir"
    tar -xzf "$tmp/$archive" -C "$release_dir" --strip-components=1

    step "Installing Python, PyTorch and FastFIB (about 6 GB; this can take 10 minutes or more)"
    # Only third-party packages are installed; a .pth file puts the FastFIB source on
    # the path. Building the two local packages with setuptools fails on NFS homes
    # (it cannot delete its temporary folder while a file in it is still open).
    if ! (cd "$release_dir" && "$uv" sync --frozen --no-dev --python "$PYTHON_VERSION" \
        --no-install-package fastfib --no-install-package fastfib-server); then
        rm -rf "$release_dir"
        fail "Installing the FastFIB software failed (see the messages above). Run the install command again;
if it fails again, send the messages above to the FastFIB developers."
    fi
    site_packages="$("$release_dir/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    printf '%s\n' "$release_dir/fastfib/src" "$release_dir/apps/server" > "$site_packages/fastfib-source.pth"

    step "Checking that FastFIB starts and can use the GPU"
    if ! "$release_dir/.venv/bin/python" - << 'PY'
import sys
import torch

import fastfib.cli
import fastfib_server.app

if not torch.cuda.is_available():
    sys.exit("PyTorch cannot use the NVIDIA GPU. The NVIDIA driver may be too old for this FastFIB version.")
x = torch.arange(1024, dtype=torch.float64, device="cuda")
if float(x @ x) != 1023 * 1024 * 2047 / 6:
    sys.exit("The GPU returned a wrong result in a test calculation.")
print(f"GPU check passed: {torch.cuda.get_device_name(0)}")
PY
    then
        rm -rf "$release_dir"
        fail "FastFIB was downloaded but cannot use the GPU on this computer (see the message above)."
    fi
    touch "$release_dir/.installed"
fi

# ---------------------------------------------------------------- models
# The trained models live outside the releases, so an update downloads only the files
# that changed. Each release lists the models it expects, with their checksums, in
# packaging/linux/models.sha256. This runs before the switch below, so a failed
# download during an update leaves the current version in place.
models_dir="$FASTFIB_HOME/models"
manifest="$release_dir/packaging/linux/models.sha256"
[ -f "$manifest" ] || fail "FastFIB $version has no list of trained models ($manifest)."
step "Checking the trained models"
mkdir -p "$models_dir"
needed=()
while read -r sum rel; do
    case "$sum" in
        *[!0-9a-f]*) fail "Unexpected checksum in $manifest: '$sum'" ;;
    esac
    case "$rel" in
        *..* | /*) fail "Unexpected model path in $manifest: '$rel'" ;;
        [23]d/*/last.pt) ;;
        *) fail "Unexpected model path in $manifest: '$rel'" ;;
    esac
    if [ -f "$models_dir/$rel" ] && echo "$sum  $models_dir/$rel" | sha256sum --status -c - 2> /dev/null; then
        continue
    fi
    needed+=("$sum $rel")
done < <(grep -v '^[[:space:]]*$' "$manifest")
total="$(grep -c -v '^[[:space:]]*$' "$manifest")"

if [ "${#needed[@]}" -gt 0 ]; then
    say "Downloading ${#needed[@]} of the $total model files (60 to 110 MB each)."
    count=0
    for entry in "${needed[@]}"; do
        sum="${entry%% *}"
        rel="${entry#* }"
        count=$((count + 1))
        say "[$count/${#needed[@]}] $rel"
        mkdir -p "$(dirname "$models_dir/$rel")"
        download "$MODELS_URL/$rel" "$models_dir/$rel.part" \
            || { rm -f "$models_dir/$rel.part"; fail "Cannot download the model $rel. Check the internet connection and run the install command again."; }
        echo "$sum  $models_dir/$rel.part" | sha256sum --status -c - \
            || { rm -f "$models_dir/$rel.part"; fail "The downloaded model $rel is damaged. Run the install command again."; }
        mv -f "$models_dir/$rel.part" "$models_dir/$rel"
    done
else
    say "All trained models are present and intact."
fi
# The server looks for the models in the release's fastfib/models.
rm -rf "$release_dir/fastfib/models"
ln -s "$models_dir" "$release_dir/fastfib/models"

# Switch to the new version in one step. This happens only after the new version
# installed and passed its checks, so a failed update leaves the current version in place.
ln -sfn "releases/$version" "$FASTFIB_HOME/current.new"
mv -T "$FASTFIB_HOME/current.new" "$FASTFIB_HOME/current"
# Remove the other versions, unless FastFIB is running from one of them (an update
# started by the launcher, or an open FastFIB window): deleting files in use fails on
# network home folders and breaks the running copy. The launcher removes them when it
# next starts.
mkdir -p "$FASTFIB_HOME/state"
if (exec 8> "$FASTFIB_HOME/state/launcher.lock" && flock -n 8); then
    for old in "$FASTFIB_HOME"/releases/*; do
        [ "$(basename "$old")" = "$version" ] || rm -rf "$old" 2> /dev/null || true
    done
fi

# ---------------------------------------------------------------- shortcuts
step "Adding FastFIB to the app menu and desktop"
mkdir -p "$FASTFIB_HOME/bin"
cat > "$FASTFIB_HOME/bin/fastfib" << EOF
#!/bin/sh
export FASTFIB_HOME='$FASTFIB_HOME'
exec "\$FASTFIB_HOME/current/packaging/linux/fastfib-launcher" "\$@"
EOF
chmod +x "$FASTFIB_HOME/bin/fastfib"

mkdir -p "$HOME/.local/bin"
ln -sfn "$FASTFIB_HOME/bin/fastfib" "$HOME/.local/bin/fastfib"

icon_dir="$DATA_HOME/icons/hicolor/scalable/apps"
mkdir -p "$icon_dir"
cp -f "$release_dir/packaging/linux/fastfib.svg" "$icon_dir/fastfib.svg"

desktop_entry="[Desktop Entry]
Type=Application
Name=FastFIB
Comment=Process FIB-SEM image volumes
Exec=$FASTFIB_HOME/bin/fastfib
Icon=fastfib
Terminal=false
Categories=Science;Education;
StartupNotify=false"
mkdir -p "$DATA_HOME/applications"
printf '%s\n' "$desktop_entry" > "$DATA_HOME/applications/fastfib.desktop"
command -v update-desktop-database > /dev/null && update-desktop-database "$DATA_HOME/applications" 2> /dev/null || true
command -v gtk-update-icon-cache > /dev/null && gtk-update-icon-cache -q -t "$DATA_HOME/icons/hicolor" 2> /dev/null || true

desktop_dir="$(xdg-user-dir DESKTOP 2> /dev/null || true)"
desktop_note=""
if [ -n "$desktop_dir" ] && [ "$desktop_dir" != "$HOME" ] && [ -d "$desktop_dir" ]; then
    printf '%s\n' "$desktop_entry" > "$desktop_dir/fastfib.desktop"
    chmod +x "$desktop_dir/fastfib.desktop"
    # Ubuntu's desktop (metadata::trusted) and Xfce (a checksum of the file) show
    # new launchers as untrusted until these are set.
    if ! command -v gio > /dev/null \
        || ! gio set "$desktop_dir/fastfib.desktop" metadata::trusted true 2> /dev/null \
        || ! gio set "$desktop_dir/fastfib.desktop" metadata::xfce-exe-checksum \
            "$(sha256sum "$desktop_dir/fastfib.desktop" | cut -d' ' -f1)" 2> /dev/null; then
        desktop_note="If the desktop icon is marked untrusted, choose 'Launch Anyway' or 'Allow Launching' the first time."
    fi
fi

# Pin to the GNOME dock on the first install only, so a user who unpins it keeps it unpinned.
if [ "$first_install" = 1 ] && command -v gsettings > /dev/null \
    && gsettings list-schemas 2> /dev/null | grep -qx org.gnome.shell; then
    favorites="$(gsettings get org.gnome.shell favorite-apps 2> /dev/null || true)"
    case "$favorites" in
        *"'fastfib.desktop'"*) ;;
        "@as []" | "[]") gsettings set org.gnome.shell favorite-apps "['fastfib.desktop']" || true ;;
        "["*"]") gsettings set org.gnome.shell favorite-apps "${favorites%]}, 'fastfib.desktop']" || true ;;
    esac
fi

step "FastFIB $version is installed"
say "Open it from the FastFIB icon on the desktop, in the dock, or by searching for 'FastFIB' in the app menu."
[ -z "$desktop_note" ] || say "$desktop_note"
}

main "$@"
