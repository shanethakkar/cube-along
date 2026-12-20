#!/usr/bin/env bash
# Optional, unmodified model. See its model card and license before use.
set -euo pipefail
cd "$(dirname "$0")/.."
url=https://huggingface.co/cubed-core/camera-tracker-v1/resolve/9192e41d566dcbd2a0ebbc44b42691be5a92d830
digest=4e72d686ed0389405695d87f6b7dbccdb3496e87142bd0a7269b0fa3efaea75c
mkdir -p checkpoints
cd checkpoints
if [[ ! -e face-pose.onnx ]]; then
  tmp=$(mktemp .model.XXXXXXXX)
  trap 'if [[ -f "$tmp" ]]; then unlink "$tmp"; fi' EXIT
  curl -fsSL --retry 2 "$url/artifacts/face-pose.onnx" -o "$tmp"
  printf '%s  %s\n' "$digest" "$tmp" | sha256sum -c -
  mv -n "$tmp" face-pose.onnx
fi
printf '%s  face-pose.onnx\n' "$digest" | sha256sum -c -

if [[ "${1:-}" == --alignment ]]; then
  # Extract only the optional classifier from the pinned upstream runtime.
  digest=e314ed3e89f5535634618a0b40b0c2fe733dd2fd188d3daa2ab9206726dacf96
  if [[ ! -e alignment-v7.onnx ]]; then
    tmp=$(mktemp .model.XXXXXXXX)
    trap 'if [[ -f "$tmp" ]]; then unlink "$tmp"; fi' EXIT
    curl -fsSL --retry 2 https://github.com/KingBobJoeIV/cubed-core/releases/download/v1.1.0/camera-tracker-v1-runtime.tar.gz |
      tar -xzO camera-tracker-v1-runtime/artifacts/alignment-classifier.onnx > "$tmp"
    printf '%s  %s\n' "$digest" "$tmp" | sha256sum -c -
    mv -n "$tmp" alignment-v7.onnx
  fi
  printf '%s  alignment-v7.onnx\n' "$digest" | sha256sum -c -
fi
