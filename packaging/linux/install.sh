#!/usr/bin/env bash
# Install or update FastFIB for the current user on Linux. No sudo needed.
#
#   wget -nv -O- https://github.com/kirchhausenlab/fastfib/releases/latest/download/install.sh | bash
#
# Environment overrides (all optional):
#   FASTFIB_HOME     install folder, without asking (default: the existing install, else asked
#                    on a first install with ~/.local/share/fastfib suggested)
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
DEFAULT_HOME="$DATA_HOME/fastfib"
# Marks a folder as a FastFIB install, written before anything else goes in. Only such a folder is
# updated, and uninstalling deletes it whole, so a first install goes only into a new or empty folder.
INSTALL_MARKER=".fastfib-install"
# What the installer writes can be changed by this user only: FastFIB runs from it as this user.
umask 022

unset PYTHONPATH PYTHONHOME VIRTUAL_ENV

say() { printf '%s\n' "$*"; }
step() { printf '\n==> %s\n' "$*"; }
fail() {
    printf '\n*** FastFIB could not be installed ***\n%s\n\n' "$*" >&2
    exit 1
}
can_ask() { { : < /dev/tty; } 2> /dev/null; }  # is there a terminal to ask in?
ask() {  # ask PROMPT -> answer on stdout, failing at the end of input; works when the script itself is piped into bash
    local answer=""
    read -r -p "$1" answer < /dev/tty || return 1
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

# ---------------------------------------------------------------- install folder
# An update goes to the existing install. A first install asks for the folder, suggesting
# DEFAULT_HOME; the folder typed is the install folder itself. FASTFIB_HOME skips the question.
free_gb() {  # free GB on the filesystem holding $1 (or its nearest existing parent)
    local dir="$1"
    while [ ! -d "$dir" ]; do dir="$(dirname "$dir")"; done
    df -Pk "$dir" | awk 'NR == 2 {print int($4 / 1048576)}'
}
is_install() { [ -d "$1" ] && [ -f "$1/$INSTALL_MARKER" ]; }
expand_path() {  # a typed path with a leading ~ expanded and trailing slashes removed
    local path="$1"
    # shellcheck disable=SC2088  # the typed text is matched, so its ~ must stay unexpanded
    case "$path" in
        "~") path="$HOME" ;;
        "~/"*) path="$HOME/${path#\~/}" ;;
    esac
    while [ "${#path}" -gt 1 ] && [ "${path%/}" != "$path" ]; do path="${path%/}"; done
    printf '%s' "$path"
}
nearest_existing() {  # $1, or its nearest parent that exists
    local dir="$1"
    while [ ! -e "$dir" ] && [ ! -L "$dir" ]; do dir="$(dirname "$dir")"; done
    printf '%s' "$dir"
}
physical_path() {  # the full path $1 with the links in its existing part resolved; fails when that part is not an open-able folder
    local base rest
    base="$(nearest_existing "$1")"
    [ -d "$base" ] || return 1
    rest="${1#"$base"}"
    rest="${rest#/}"
    base="$(cd "$base" 2> /dev/null && pwd -P)" || return 1
    if [ -z "$rest" ]; then
        printf '%s' "$base"
    elif [ "$base" = / ]; then
        printf '/%s' "$rest"
    else
        printf '%s/%s' "$base" "$rest"
    fi
}
home_problem() {  # why the folder $1 (a full path without links) cannot hold FastFIB; nothing when it can
    local dir="$1" parent
    case "$dir" in
        *[!A-Za-z0-9._/+@,-]*)
            echo "The folder path may contain only letters, digits and . _ - + @ , (no spaces or other signs): $dir"
            return
            ;;
    esac
    case "$dir/" in
        */./* | */../*)
            echo "Please type the folder path without '.' or '..' parts: $dir"
            return
            ;;
    esac
    if [ -e "$dir" ]; then
        [ -d "$dir" ] || { echo "$dir is a file, not a folder."; return; }
        { [ -r "$dir" ] && [ -w "$dir" ] && [ -x "$dir" ]; } || { echo "You cannot write to the folder $dir."; return; }
        if ! is_install "$dir" && [ -n "$(find "$dir" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
            echo "$dir already holds other files. FastFIB goes only into a new or empty folder, because removing FastFIB later deletes the whole folder."
            return
        fi
    else
        parent="$(nearest_existing "$dir")"
        { [ -w "$parent" ] && [ -x "$parent" ]; } || { echo "You cannot create folders in $parent."; return; }
    fi
    if [ ! -L "$dir/current" ] && [ "$(free_gb "$dir")" -lt "$NEEDED_GB" ]; then
        echo "There is not enough free space for FastFIB in $dir (free: $(free_gb "$dir") GB, needed: $NEEDED_GB GB)."
    fi
}
prepare_home() {  # create the folder $1 (changeable by this user only), check that programs can run from it, mark it; nothing when that worked
    local dir="$1" created="" probe
    if [ ! -d "$dir" ]; then
        created="$dir"
        while [ ! -e "$(dirname "$created")" ]; do created="$(dirname "$created")"; done
        mkdir -p "$dir" 2> /dev/null || { echo "Cannot create the folder $dir."; return; }
    fi
    if ! chmod 755 "$dir" 2> /dev/null; then
        [ -z "$created" ] || rm -rf "$created"
        echo "Cannot set the permissions of the folder $dir."
        return
    fi
    # A disk mounted 'noexec' lets files be written but no program be run from them.
    probe="$dir/.fastfib-run-test.$$"
    if ! { printf '#!/bin/sh\nexit 0\n' > "$probe" && chmod 700 "$probe"; } 2> /dev/null; then
        rm -f "$probe"
        [ -z "$created" ] || rm -rf "$created"
        echo "Cannot write to the folder $dir."
        return
    fi
    if ! "$probe" 2> /dev/null; then
        rm -f "$probe"
        [ -z "$created" ] || rm -rf "$created"
        echo "Programs cannot be run from $dir: its disk does not allow it (it is mounted 'noexec'). Choose a folder on another disk."
        return
    fi
    rm -f "$probe"
    [ -f "$dir/$INSTALL_MARKER" ] \
        || printf 'FastFIB install folder: uninstalling FastFIB deletes this whole folder.\n' > "$dir/$INSTALL_MARKER" \
        || echo "Cannot write to the folder $dir."
}
others_can_replace() {  # the first folder holding $1 in which someone else can rename or replace things; nothing when none
    local dir me user stop=/ home info mode owner group
    me="$(id -u)"
    user="$(id -un)"
    # Inside the home folder only the folders up to it count: whoever can replace those can replace everything in it.
    home="$(cd "$HOME" 2> /dev/null && pwd -P)" || home=""
    case "$1/" in "$home"/*) [ -z "$home" ] || stop="$home" ;; esac
    dir="$(dirname "$1")"
    while :; do
        info="$(stat -c '%a %u %G' "$dir" 2> /dev/null)" || info=""
        if [ -n "$info" ]; then
            read -r mode owner group <<< "$info"
            mode=$((8#$mode))
            # A folder's owner can always rename what is in it; others can when they may write to it
            # and it lacks the sticky bit. A group named after the user is taken as the user's own.
            if { [ "$owner" != "$me" ] && [ "$owner" != 0 ]; } \
                || { [ $((mode & 01000)) = 0 ] \
                    && { [ $((mode & 02)) != 0 ] || { [ $((mode & 020)) != 0 ] && [ "$group" != "$user" ]; }; }; }; then
                printf '%s' "$dir"
                return 0
            fi
        fi
        { [ "$dir" != "$stop" ] && [ "$dir" != / ]; } || return 0
        dir="$(dirname "$dir")"
    done
}
risk_note() {
    say ""
    say "Note: other people can rename or replace what is inside $1."
    say "Someone could use that to swap FastFIB for a program that would then run under your account."
    say "A folder that only you can change, such as one in your home folder, is safer."
}
installed_home() {  # the folder of an existing install: the one ~/.local/bin/fastfib starts, else the suggested one
    local target
    target="$(readlink "$HOME/.local/bin/fastfib" 2> /dev/null)" || target=""
    case "$target" in
        /*/bin/fastfib)
            if is_install "${target%/bin/fastfib}"; then
                printf '%s' "${target%/bin/fastfib}"
                return 0
            fi
            ;;
    esac
    is_install "$DEFAULT_HOME" || return 1
    printf '%s' "$DEFAULT_HOME"
}
choose_home() {  # first install, asked in the terminal: sets FASTFIB_HOME to the folder typed (or the suggested one)
    local choice dir problem risky answer
    say ""
    say "Where should FastFIB be installed? It needs about $NEEDED_GB GB."
    say "FastFIB goes into exactly the folder you type, which must be new or empty:"
    say "removing FastFIB later deletes that whole folder."
    while :; do
        choice="$(ask "Install folder (press Enter for $DEFAULT_HOME): ")" \
            || fail "No install folder was chosen, so nothing was installed."
        dir="$(expand_path "${choice:-$DEFAULT_HOME}")"
        case "$dir" in
            /*) ;;
            *)
                say "Please type a full folder path starting with '/' (or '~/')."
                continue
                ;;
        esac
        if ! dir="$(physical_path "$dir")"; then
            say "That folder cannot be used: part of its path is a file, a broken link or a folder you cannot open."
            continue
        fi
        problem="$(home_problem "$dir")"
        if [ -n "$problem" ]; then
            say "$problem"
            continue
        fi
        risky="$(others_can_replace "$dir")"
        if [ -n "$risky" ]; then
            risk_note "$risky"
            answer="$(ask "Press Enter to install there anyway, or type n to choose another folder: ")" \
                || fail "No install folder was chosen, so nothing was installed."
            case "$answer" in
                [nN]*) continue ;;
            esac
        fi
        problem="$(prepare_home "$dir")"
        if [ -n "$problem" ]; then
            say "$problem"
            continue
        fi
        FASTFIB_HOME="$dir"
        return 0
    done
}

home=""
if [ -n "${FASTFIB_HOME:-}" ]; then
    home="$(expand_path "$FASTFIB_HOME")"
elif existing="$(installed_home)"; then
    home="$existing"
elif can_ask; then
    choose_home
else
    home="$DEFAULT_HOME"
fi
if [ -n "$home" ]; then
    case "$home" in
        /*) ;;
        *) fail "The install folder must be a full path starting with '/': $home" ;;
    esac
    resolved="$(physical_path "$home")" \
        || fail "The install folder $home cannot be used: part of its path is a file, a broken link or a folder you cannot open."
    problem="$(home_problem "$resolved")"
    [ -z "$problem" ] || fail "$problem"
    if [ ! -L "$resolved/current" ]; then
        risky="$(others_can_replace "$resolved")"
        [ -z "$risky" ] || risk_note "$risky"
    fi
    problem="$(prepare_home "$resolved")"
    [ -z "$problem" ] || fail "$problem"
    FASTFIB_HOME="$resolved"
fi
say "Install folder: $FASTFIB_HOME"

# One installer at a time per folder, also across computers that share it (on a network drive).
mkdir -p "$FASTFIB_HOME/state"
exec 7<> "$FASTFIB_HOME/state/installer.lock"
flock -n 7 || fail "FastFIB is already being installed or updated in $FASTFIB_HOME, on this or another computer.
Wait for that to finish, then try again."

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
# Remove the other versions, unless FastFIB is running from one of them on this or another
# computer that shares this folder (an update started by the launcher, or an open FastFIB
# window): every running launcher holds state/running.lock shared, so the exclusive lock is
# free only when none runs. Deleting files in use fails on network home folders and breaks
# the running copy. The launcher removes them when it next starts.
(
    exec 8<> "$FASTFIB_HOME/state/running.lock"
    flock -x -n 8 || exit 0
    for old in "$FASTFIB_HOME"/releases/*; do
        [ "$(basename "$old")" = "$version" ] || rm -rf "$old" 2> /dev/null || true
    done
)

# ---------------------------------------------------------------- shortcuts
step "Adding FastFIB to the app menu and desktop"
mkdir -p "$FASTFIB_HOME/bin"
cat > "$FASTFIB_HOME/bin/fastfib" << EOF
#!/bin/sh
export FASTFIB_HOME='$FASTFIB_HOME'
exec "\$FASTFIB_HOME/current/packaging/linux/fastfib-launcher" "\$@"
EOF
chmod +x "$FASTFIB_HOME/bin/fastfib"

# The link is also how a later run of the install command finds this install folder.
mkdir -p "$HOME/.local/bin"
link_note=""
if [ -e "$HOME/.local/bin/fastfib" ] && [ ! -L "$HOME/.local/bin/fastfib" ]; then
    link_note="$HOME/.local/bin/fastfib is another program and was left as it is. To update or remove FastFIB, use $FASTFIB_HOME/bin/fastfib."
else
    ln -sfn "$FASTFIB_HOME/bin/fastfib" "$HOME/.local/bin/fastfib"
fi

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
[ -z "$link_note" ] || say "$link_note"
}

main "$@"
