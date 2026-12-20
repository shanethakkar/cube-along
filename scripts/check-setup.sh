#!/usr/bin/env bash
# Offline development checks. Never open a camera or read personal video.
set -euo pipefail
cd "$(dirname "$0")/.."

git --version
git branch --show-current
if [[ "$(git remote get-url origin 2>/dev/null || true)" =~ ^(https://github.com/|git@github.com:)shanethakkar/cube-along(\.git)?$ ]]; then
  echo "CubeAlong origin configured locally. Remote access untested."
else
  echo "Check origin against shanethakkar/cube-along."
fi
if ! git var GIT_AUTHOR_IDENT >/dev/null 2>&1; then
  echo "Git author identity is missing."
fi

python3 --version
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11+ required")'
if command -v node >/dev/null; then
node --version
node --input-type=module -e '
  import { test } from "node:test";
  import assert from "node:assert/strict";
  test("Node runtime", () => assert.equal(typeof fetch, "function"));
'
fi

ffmpeg -version | sed -n '1p'
frames=$(
  ffmpeg -v error -f lavfi -i testsrc2=size=640x480:rate=30 \
    -frames:v 30 -c:v ffv1 -f matroska - |
  ffmpeg -v error -i pipe:0 -f framemd5 - |
  awk '/^0,/ {count++} END {print count+0}'
)
echo "Synthetic video frames decoded: $frames/30"
[[ "$frames" == 30 ]] || exit 1

if command -v firefox >/dev/null; then
  firefox --version
else
  echo "Firefox unavailable. Check for another browser."
fi
if compgen -G '/dev/video*' >/dev/null; then
  printf 'Visible video device: %s\n' /dev/video*
else
  echo "No video device visible here. Live capture unverified."
fi
