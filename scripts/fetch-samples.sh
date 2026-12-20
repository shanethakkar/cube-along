#!/usr/bin/env bash
# Fetch the two development recordings and optionally one additional check.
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
fetch_sample 5560e0f6682fe68ed5dc373408f958f43e2f9b1c31a94ea6c781a21003d17388 "$review/scramble.json"
fetch_sample 8555758048649ddf530aa53b3462416dcf2905e300ad69eb4267508f5091e5ca "$evaluation/scramble.json"
fetch_sample 8ce03f480df576e099ef29279a217de7744301b1a08e6e02de201791384d9da6 "$evaluation/cube_session.json"

if [[ "${1:-}" == --extra ]]; then
  extra=captures/140952b1abfa4932932b24ee4ad74c59
  fetch_sample 7c599c433485c88721a33ddef98d4db31320c1ec4bf1987b3cf35875fa09411d "$extra/rights_record.json"
  fetch_sample b417cdea5e04c9487869570f06aabba2bb8422021f25724118a527d9efddd34f "$extra/scramble.json"
  fetch_sample 27d55e9e55fa5e294f50aaa380892f5968273afb9ea978900a7f74558e2fc045 "$extra/cube_session.json"
  fetch_sample 101c2ae4e4711f7ec2a6f2229da6f95113b0fa9fcf8e8b7bc39d1433d02825d2 "$extra/video.mp4"
fi
