#!/bin/sh
# MiniCPM-o 4.5 on 127.0.0.1 for the experimental Live observer.
# See docs/live-observer.md. Everything it installs goes in DIR.
set -eu

REPO=mlx-community/MiniCPM-o-4_5-4bit
REVISION=592c09d85e7bffbc8f8e45a417aa8e9a96119814
NEED_GB=9

usage() {
  echo "usage: serve.sh fetch DIR         download the model and its environment (about 7 GB)" >&2
  echo "       serve.sh run DIR [PORT]    serve it on 127.0.0.1 (default port 18791)" >&2
  exit 2
}

[ $# -ge 2 ] || usage
here=$(cd "$(dirname "$0")" && pwd)
command=$1
mkdir -p "$2"
dir=$(cd "$2" && pwd)

case $command in
fetch)
  free=$(df -g "$dir" | awk 'NR == 2 { print $4 }')
  if [ "$free" -lt "$NEED_GB" ]; then
    echo "$dir has $free GB free. This needs $NEED_GB GB." >&2
    exit 1
  fi
  export UV_CACHE_DIR="$dir/uv-cache" HF_HOME="$dir/hf"
  [ -x "$dir/venv/bin/python" ] || uv venv --python 3.12 "$dir/venv"
  uv pip install --python "$dir/venv/bin/python" -r "$here/requirements.txt"
  "$dir/venv/bin/hf" download "$REPO" --revision "$REVISION" --local-dir "$dir/model"
  ;;
run)
  if [ ! -x "$dir/venv/bin/python" ] || [ ! -f "$dir/model/config.json" ]; then
    echo "nothing installed in $dir. Run: $0 fetch $dir" >&2
    exit 1
  fi
  # No network, no prompt cache on disk, no kept images. At ERROR level the
  # server can log a whole rejected image, so only CRITICAL is safe.
  cd "$dir"
  export HF_HUB_OFFLINE=1 HF_HOME="$dir/hf" APC_ENABLED=0 APC_DISK_ENABLED=0
  exec "$dir/venv/bin/python" -m mlx_vlm.server --host 127.0.0.1 --port "${3:-18791}" \
    --model "$dir/model" --vision-cache-size 0 --max-num-seqs 1 --log-level CRITICAL
  ;;
*) usage ;;
esac
