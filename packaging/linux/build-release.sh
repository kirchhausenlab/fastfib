#!/usr/bin/env bash
set -euo pipefail

tag="${1:?usage: build-release.sh TAG OUT_DIR}"
out="${2:?usage: build-release.sh TAG OUT_DIR}"
[[ "$tag" =~ ^v[0-9]+(\.[0-9]+)*$ ]] || { echo "Release tags look like v0.1.0 (got '$tag')." >&2; exit 1; }

root="$(git rev-parse --show-toplevel)"
cd "$root"
[ -f apps/web/dist/index.html ] || { echo "apps/web/dist is missing; build the web UI first." >&2; exit 1; }

mkdir -p "$out"
out="$(cd "$out" && pwd -P)"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT

name="fastfib-$tag"
mkdir "$stage/$name"
git archive --format=tar "$tag^{commit}" | tar -x -C "$stage/$name"
cp -r apps/web/dist "$stage/$name/apps/web/dist"
printf '%s\n' "$tag" > "$stage/$name/VERSION"

tar -czf "$out/$name.tar.gz" -C "$stage" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
git show "$tag^{commit}:packaging/linux/install.sh" > "$out/install.sh"
printf '%s\n' "$tag" > "$out/VERSION"
ls -l "$out"
