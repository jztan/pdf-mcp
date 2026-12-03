#!/bin/bash
# Cross-hardware indexing benchmark: everything one cloud box runs, in one
# session, on Ubuntu 24.04. scripts/hwbench_launch.py starts it from the
# instance's user-data after unpacking the payload into ~/work (pdf-mcp at a
# fixed commit, the timing corpus, the scanned 10-K set and its question set,
# the query texts, the vector sample and its reference vectors); the
# user-data then uploads ~/results and shuts the box down.
#
# usage: hwbench_box.sh MACHINE ARM
#   MACHINE  label for the results (e.g. c8g.2xlarge)
#   ARM      cpu | cuda | remote (the embedding path hwbench_warm must see)
#
# Every phase writes "<epoch> <phase>" to results/phases.log (and PUTs it to
# $PROGRESS_URL when set), so setup time and each step's wall time come from
# the box's own clock. The last line is "<epoch> done" on success or
# "<epoch> failed <phase>" on the first setup error.
set -uo pipefail
MACHINE=$1 ARM=$2
W=$HOME/work R=$HOME/results
mkdir -p "$W" "$R"
exec > >(tee -a "$R/run.log") 2>&1

PHASE=start
progress() {
  [ -n "${PROGRESS_URL:-}" ] && curl -fsS -m 20 -X PUT --upload-file "$R/phases.log" "$PROGRESS_URL" || true
}
phase() { PHASE=$1; echo "$(date +%s) $1" | tee -a "$R/phases.log"; progress; }
fail() { echo "$(date +%s) failed $PHASE" | tee -a "$R/phases.log"; progress; exit 1; }
trap fail ERR
# A measured step that exits non-zero is logged and the session goes on, so
# one bad step still leaves every other number from the box.
run() { "$@" || echo "$(date +%s) warn $PHASE exit $?" | tee -a "$R/phases.log"; }

phase packages
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tesseract-ocr tesseract-ocr-eng >/dev/null
tesseract --version > "$R/tesseract.txt" 2>&1
dpkg-query -W tesseract-ocr libtesseract5 >> "$R/tesseract.txt" || true
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH=$HOME/.local/bin:$PATH

phase verify
cd "$W/pdf-mcp"
echo 3.13 > .python-version
python3 scripts/hwbench_corpus.py verify "$W/timing_corpus.json" "$W/timing"

phase uv_sync
uv sync --frozen -q
export OMP_THREAD_LIMIT=1 PDF_MCP_BACKGROUND_EMBED=0 PDF_MCP_CACHE_TTL=8760
[ "$ARM" = cpu ] && export PDF_MCP_CUDA=0
uv run python -c "import json,sys; sys.path.insert(0,'scripts'); from bench_env import environment; print(json.dumps(environment()))" > "$R/env.json"
{ echo "machine=$MACHINE arm=$ARM nproc=$(nproc)"; lscpu; } > "$R/cpu.txt"
cat "$W"/timing/corpus/*.pdf "$W"/timing/held/*.pdf > /dev/null  # first read off a fresh EBS volume is slow

phase setup_done
phase index
run uv run python scripts/hwbench_warm.py --arm "$ARM" --label "$MACHINE" \
  --cache-dir "$W/c_timing" --out "$R/index.json" "$W/timing/corpus"

phase recheck
run uv run python scripts/hwbench_warm.py --arm "$ARM" --label "$MACHINE" \
  --cache-dir "$W/c_timing" --out "$R/recheck.json" "$W/timing/corpus"

phase latency
run uv run python scripts/hwbench_latency.py --label "$MACHINE" --cache-dir "$W/c_timing" \
  --queries "$W/queries.json" --out "$R/latency.json" "$W/timing/corpus"

phase incremental
cp "$W"/timing/held/*.pdf "$W/timing/corpus/"
run uv run python scripts/hwbench_warm.py --arm "$ARM" --label "$MACHINE" \
  --cache-dir "$W/c_timing" --out "$R/incremental.json" "$W/timing/corpus"

phase vectors
run uv run python scripts/hwbench_vectors.py encode "$W/units.json" --out "$R/vectors.npy" \
  --ref "$W/ref.npy" --json "$R/vectors.json"

phase ocr
run uv run python scripts/benchmark_scanned_corpus.py score --arm scanned \
  --warm-args '{"ocr": "auto"}' --no-embeddings --fresh --mode keyword \
  --label "ocr-$MACHINE"
run cp benchmark_data/financial_reports/scanned_corpus_ocr-"$MACHINE"_keyword.json "$R/ocr.json"

trap - ERR
phase done
