#!/usr/bin/env bash
# Fetch only the two recordings used by the review and manual spot check.
# Cubed Data V1 © 2026 Manas https://github.com/KingBobJoeIV
# https://creativecommons.org/licenses/by-sa/4.0/
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p local-data/cubed-v1
cd local-data/cubed-v1
source_url=https://huggingface.co/datasets/cubed-core/cubed-data-v1/resolve/8389a6784342fdb4437cd12556dc0e92a51b33f2
review=captures/bef12b32179b4409bbb45a032f2fec7a
evaluation=captures/079b18ce0cf14f89bb68fc725e6873db
temp=$(mktemp -d .download.XXXXXXXX)
trap 'if [[ -f "$temp/file" ]]; then unlink "$temp/file"; fi; rmdir "$temp"' EXIT

fetch_sample() {
  local digest="$1" path="$2"
  if [[ ! -e "$path" ]]; then
    mkdir -p "$(dirname "$path")"
    curl --fail --silent --show-error --location --retry 2 "$source_url/$path" -o "$temp/file"
    printf '%s  %s\n' "$digest" "$temp/file" | sha256sum -c --status
    mv -n "$temp/file" "$path"
  fi
  printf '%s  %s\n' "$digest" "$path" | sha256sum -c -
}

fetch_sample 8f366f4c03f327aff08836922c0c35dc44ca744303f96c36c46c53a43b969147 LICENSES/DATASET.md
fetch_sample e743b1bb49efbb2de7cbc0d113b91bd2bb6496a078a1086ce50c49a2a7e8ce2c "$review/rights_record.json"
fetch_sample 1941a640386e833b5941b7389afecac1a0cdbfacd9bca7ce50627db1eca19339 "$review/clip_ble_ground_truth.json"
fetch_sample d18f6d82f23444bfad2361e99d3220f62ec148fd471a5f69861f5b9413e4d12f "$review/video.mp4"
fetch_sample 6b06b9c8a17935563c412e7b7a2e814d43dc5ea015902640ea8a3696fa055bda "$evaluation/rights_record.json"
fetch_sample 106abc779bb8ef3ddc6d6a86a62b4a0b2e5ab115ad1bdfb6b77ee8b1930c3d2f "$evaluation/video.mp4"
