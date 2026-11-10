#!/usr/bin/env bash
# Download the bundled trained models into a development checkout.
#
#   packaging/fetch-models.sh [DEST]
#
# DEST defaults to fastfib/models in this checkout, where the server looks for
# them. The models and their checksums are listed in packaging/linux/models.sha256;
# a file that is present with the right checksum is not downloaded again, and a
# download with a wrong checksum is refused. The installed app does the same for
# its own copy (see packaging/linux/install.sh).
#
# Environment overrides (for testing):
#   FASTFIB_MODELS_URL       where the models are downloaded from
#   FASTFIB_MODELS_MANIFEST  the checksum list to use
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MODELS_URL="${FASTFIB_MODELS_URL:-https://fastfib-project.s3.amazonaws.com/models}"
manifest="${FASTFIB_MODELS_MANIFEST:-$root/packaging/linux/models.sha256}"
dest="${1:-$root/fastfib/models}"

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}
download() {  # download URL FILE
    if command -v curl > /dev/null; then
        curl -fL --retry 3 --progress-bar -o "$2" "$1"
    elif command -v wget > /dev/null; then
        wget -q --show-progress -O "$2" "$1"
    else
        fail "Neither 'curl' nor 'wget' is installed."
    fi
}

[ -f "$manifest" ] || fail "Missing the list of trained models: $manifest"
mkdir -p "$dest"
needed=()
total=0
while read -r sum rel; do
    case "$sum" in
        *[!0-9a-f]*) fail "Unexpected checksum in $manifest: '$sum'" ;;
    esac
    case "$rel" in
        *..* | /*) fail "Unexpected model path in $manifest: '$rel'" ;;
        [23]d/*/last.pt) ;;
        *) fail "Unexpected model path in $manifest: '$rel'" ;;
    esac
    total=$((total + 1))
    if [ -f "$dest/$rel" ] && echo "$sum  $dest/$rel" | sha256sum --status -c - 2> /dev/null; then
        continue
    fi
    needed+=("$sum $rel")
done < <(grep -v '^[[:space:]]*$' "$manifest")

if [ "${#needed[@]}" -eq 0 ]; then
    echo "All $total model files are present and intact in $dest."
    exit 0
fi

echo "Downloading ${#needed[@]} of the $total model files into $dest."
count=0
for entry in "${needed[@]}"; do
    sum="${entry%% *}"
    rel="${entry#* }"
    count=$((count + 1))
    echo "[$count/${#needed[@]}] $rel"
    mkdir -p "$(dirname "$dest/$rel")"
    download "$MODELS_URL/$rel" "$dest/$rel.part" \
        || { rm -f "$dest/$rel.part"; fail "Cannot download the model $rel."; }
    echo "$sum  $dest/$rel.part" | sha256sum --status -c - \
        || { rm -f "$dest/$rel.part"; fail "The downloaded model $rel does not match its checksum; it was not kept."; }
    mv -f "$dest/$rel.part" "$dest/$rel"
done
echo "Done: $total model files in $dest."
