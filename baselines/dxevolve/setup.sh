#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
target=${1:?Usage: setup.sh NEW_CHECKOUT_DIRECTORY}
if [[ -e "$target" ]]; then echo 'Use a new directory; existing experiments are never overwritten.' >&2; exit 1; fi
git clone https://github.com/yhao-wang/DxEvolve.git "$target"
git -C "$target" checkout --detach 64f6e5d9715dcbb77c21b835a56e01788fa31a24
git -C "$target" apply --check "$here/native-adapter.patch"
git -C "$target" apply "$here/native-adapter.patch"
mkdir -p "$target/local_experiment"
cp "$here/local_experiment/"*.py "$here/local_experiment/"*.txt "$target/local_experiment/"
printf '\n/local_data/\n/local_runs/\n/.venv/\n' >> "$target/.git/info/exclude"
printf 'Prepared native DxEvolve checkout: %s\n' "$target"
