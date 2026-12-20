#!/usr/bin/env bash
# Run a separate, locally installed Cubed Core checkout on a public capture.
# No sensor log is passed to the upstream decoder.
set -euo pipefail
umask 077
if [[ $# != 3 ]]; then
  echo "Usage: bash scripts/run-cubed-core.sh CORE_CHECKOUT CAPTURE NEW_OUTPUT_DIR" >&2
  exit 2
fi
core=$(realpath "$1")
clip=$(realpath "$2")
assets="$core/workspace/release-assets"
models="$assets/camera-tracker-v1-runtime/artifacts"
export CUBED_RECORDING_ID
CUBED_RECORDING_ID=$(basename "$clip")
[[ $CUBED_RECORDING_ID =~ ^[a-f0-9]{32}$ && -f "$clip/video.mp4" ]] || {
  echo "Expected a Cubed Data V1 capture directory" >&2
  exit 2
}
export CUBED_SCRAMBLE
CUBED_SCRAMBLE=$(python3 - "$clip/scramble.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    data = json.load(stream)
if "recording_start_facelets" in data["initial_state"]:
    sys.exit("The upstream workflow requires a frame-zero scramble. Skip on-camera scrambles.")
print(data["scramble"]["notation"])
PY
)
[[ -x "$core/.venv/bin/python3" && -f "$assets/trust_v1_numpy.npz" ]] || {
  echo "Set up the upstream environment and release assets first" >&2
  exit 2
}
mkdir "$3"
out=$(realpath "$3")
export PATH="$core/.venv/bin:$PATH"
export LD_LIBRARY_PATH
LD_LIBRARY_PATH=$(find "$core/.venv/lib/python3.12/site-packages/nvidia" -type d -name lib | paste -sd :)
export CUBED_RESEARCH_DECODE_EXECUTE=1 CUBED_GPU_BATCH=12 CUBED_ORT_REQUIRE_CUDA=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export CUBED_CENTROIDS="$assets/calibration_gan12.json"
export CUBED_TRUST_NPZ="$assets/trust_v1_numpy.npz"
export CUBED_FACE_POSE_MODEL="$models/face-pose.onnx"
export CUBED_ALIGNED_MODEL="$models/alignment-classifier.onnx"
export CUBED_RESULT_VIDEO_INPUT="$clip/video.mp4" CUBED_RESULT_JSON="$out/result.json"
# The upstream scripts use the tag for scratch files under /tmp.
tag="ca$(python3 -c 'import secrets; print(secrets.token_hex(12))')"
cd "$core"
echo "Running $tag. Progress and timings are in $out/run.log"
{ time scripts/run_research_reads.sh "$tag" --video "$clip/video.mp4"; } > "$out/run.log" 2>&1
