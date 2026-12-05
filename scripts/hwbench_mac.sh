#!/bin/bash
# Cross-hardware indexing benchmark: the two Mac arms (fastembed CPU, and
# llama-server on Metal through the remote backend), run on the Mac itself.
# Mirrors scripts/hwbench_box.sh: same timing corpus, same per-step scripts,
# plus the medians of 3 indexing runs per arm and the graded quality check.
#
# usage: hwbench_mac.sh HW OUT
#   HW   folder holding timing/{corpus,held}, units.json and ref.npy
#   OUT  results folder (created; must not exist yet)
#
# Env: GGUF (default ~/models/bge-small-en-v1.5-q8_0.gguf), MODES_DATA
# (dataset dir with manifest.json and queries.json for the 184-query quality
# check), QUERIES (query texts for latency), RUNS (default 3); SKIP_VERIFY
# and SKIP_OCR are for a smoke test on a tiny HW folder.
#
# Metal points pdf-mcp at llama-server through a config.toml under a private
# HOME, so the user's own ~/.config/pdf-mcp is never touched. Python is the
# repo venv's, called directly, so the HOME override does not move uv's cache.
set -uo pipefail
HW=$1 OUT=$2
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=$REPO/.venv/bin/python
GGUF=${GGUF:-$HOME/models/bge-small-en-v1.5-q8_0.gguf}
QUERIES=${QUERIES:-$REPO/benchmark_data/corpus_search/queries.json}
RUNS=${RUNS:-3}
PORT=8091
[ -e "$OUT" ] && { echo "ERROR: $OUT exists"; exit 2; }
mkdir -p "$OUT"
W=$OUT/work
mkdir -p "$W"
exec > >(tee -a "$OUT/run.log") 2>&1
cd "$REPO"

phase() { echo "$(date +%s) $*" | tee -a "$OUT/phases.log"; }
run() { "$@" || echo "$(date +%s) warn exit $? :: $*" | tee -a "$OUT/phases.log"; }

export PDF_MCP_BACKGROUND_EMBED=0 PDF_MCP_CACHE_TTL=8760 OMP_THREAD_LIMIT=1
$PY -c "import json,sys; sys.path.insert(0,'scripts'); from bench_env import environment; print(json.dumps(environment()))" > "$OUT/env.json"
{ sysctl -n machdep.cpu.brand_string; sysctl -n hw.ncpu; pmset -g batt | head -1; } > "$OUT/cpu.txt"
git rev-parse HEAD > "$OUT/commit.txt"
[ -n "${SKIP_VERIFY:-}" ] || $PY scripts/hwbench_corpus.py verify "$REPO/benchmark_data/hardware_bench/timing_corpus.json" "$HW/timing" || exit 2

LLAMA_PID=
start_llama() {
  phase llama_start
  llama-server -m "$GGUF" --embeddings --pooling cls -ub 512 -b 512 -ngl 99 \
    --host 127.0.0.1 --port $PORT > "$OUT/llama-server.log" 2>&1 &
  LLAMA_PID=$!
  for _ in $(seq 1 60); do
    curl -fsS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "ERROR: llama-server did not come up"; return 1
}
stop_llama() { [ -n "$LLAMA_PID" ] && kill "$LLAMA_PID" 2>/dev/null; wait "$LLAMA_PID" 2>/dev/null; LLAMA_PID=; }
trap stop_llama EXIT

for ARM in cpu metal; do
  if [ "$ARM" = metal ]; then
    WARM_ARM=remote
    H=$W/home_metal
    mkdir -p "$H/.config/pdf-mcp" "$H/.cache"
    ln -sfn "$HOME/.cache/huggingface" "$H/.cache/huggingface"
    printf '[embedding]\nbackend = "openai"\nbase_url = "http://127.0.0.1:%s/v1"\nmodel = "bge-small-en-v1.5"\n' \
      $PORT > "$H/.config/pdf-mcp/config.toml"
    start_llama || exit 1
    ENV=(env HOME="$H" PDF_MCP_CUDA=0)
    run "${ENV[@]}" $PY scripts/hwbench_warm.py --arm remote --check-only
  else
    WARM_ARM=cpu
    ENV=(env PDF_MCP_CUDA=0)
  fi
  for r in $(seq 1 "$RUNS"); do
    C=$W/c_${ARM}_$r D=$W/corpus_${ARM}_$r
    rm -rf "$C" "$D"; mkdir -p "$D"
    cp -p "$HW"/timing/corpus/*.pdf "$D/"
    phase "$ARM index $r"
    run "${ENV[@]}" $PY scripts/hwbench_warm.py --arm $WARM_ARM --label "mac-$ARM-$r" \
      --cache-dir "$C" --out "$OUT/index_${ARM}_$r.json" "$D"
    if [ "$r" = 1 ]; then
      phase "$ARM recheck"
      run "${ENV[@]}" $PY scripts/hwbench_warm.py --arm $WARM_ARM --label "mac-$ARM" \
        --cache-dir "$C" --out "$OUT/recheck_$ARM.json" "$D"
      phase "$ARM latency"
      run "${ENV[@]}" $PY scripts/hwbench_latency.py --label "mac-$ARM" --cache-dir "$C" \
        --queries "$QUERIES" --out "$OUT/latency_$ARM.json" "$D"
    fi
    phase "$ARM incremental $r"
    cp -p "$HW"/timing/held/*.pdf "$D/"
    run "${ENV[@]}" $PY scripts/hwbench_warm.py --arm $WARM_ARM --label "mac-$ARM-$r" \
      --cache-dir "$C" --out "$OUT/incremental_${ARM}_$r.json" "$D"
    [ "$r" -gt 1 ] && rm -rf "$C" "$D"
  done
  phase "$ARM vectors"
  run "${ENV[@]}" $PY scripts/hwbench_vectors.py encode "$HW/units.json" --out "$OUT/vectors_$ARM.npy" \
    --ref "$HW/ref.npy" --json "$OUT/vectors_$ARM.json"
  if [ -n "${MODES_DATA:-}" ]; then
    phase "$ARM quality"
    mkdir -p "$OUT/quality_$ARM"
    run "${ENV[@]}" $PY scripts/benchmark_corpus_modes.py --data-dir "$MODES_DATA" \
      --cache-dir "$W/c_modes_$ARM" --out-dir "$OUT/quality_$ARM"
  fi
  [ "$ARM" = metal ] && stop_llama
done

if [ -z "${SKIP_OCR:-}" ]; then
phase ocr
run env PDF_MCP_CUDA=0 $PY scripts/benchmark_scanned_corpus.py score --arm scanned \
  --warm-args '{"ocr": "auto"}' --no-embeddings --fresh --mode keyword --label ocr-mac-m4pro
run cp benchmark_data/financial_reports/scanned_corpus_ocr-mac-m4pro_keyword.json "$OUT/ocr.json"
fi
phase done
