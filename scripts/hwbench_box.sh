#!/bin/bash
# Cross-hardware indexing benchmark: everything one cloud box runs, in one
# session, on Ubuntu 24.04. scripts/hwbench_launch.py starts it from the
# instance's user-data after unpacking the payload into ~/work (pdf-mcp at a
# fixed commit, the timing corpus, the scanned 10-K set and its question set,
# the query texts, the vector sample and its reference vectors); the
# user-data then uploads ~/results and shuts the box down.
#
# usage: hwbench_box.sh MACHINE ARM [STEPS]
#   MACHINE  label for the results (e.g. c8g.2xlarge)
#   ARM      cpu | cuda | remote (the embedding path hwbench_warm must see)
#   STEPS    all (default) | latency: setup, index and latency only, for a
#            rerun of the per-stage search timing without the OCR hours
#
# Every phase writes "<epoch> <phase>" to results/phases.log (and PUTs it to
# $PROGRESS_URL when set), so setup time and each step's wall time come from
# the box's own clock. The last line is "<epoch> done" on success or
# "<epoch> failed <phase>" on the first setup error.
#
# The accelerator arms add setup phases before setup_done, so their setup
# fails fast (inside the 1 h debug cap) instead of timing a CPU fallback:
#   cuda    (g6, Deep Learning Base GPU AMI) swaps onnxruntime for
#           onnxruntime-gpu of the same version plus the CUDA 12 runtime
#           wheels it needs, sets PDF_MCP_CUDA=1, and checks that the CUDA
#           provider is really active.
#   remote  (inf2, Neuron PyTorch 2.9 DLAMI) compiles bge-small for
#           Inferentia2 in the AMI's torch-neuronx venv, serves it with
#           scripts/hwbench_embed_server.py on 127.0.0.1, points pdf-mcp at
#           it and checks that the remote backend passed its startup check.
set -uo pipefail
MACHINE=$1 ARM=$2 STEPS=${3:-all}
case $STEPS in all|latency) ;; *) echo "ERROR: STEPS $STEPS"; exit 2 ;; esac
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
# The DLAMIs can still hold the apt lock from first-boot upgrades: wait for it.
APT_WAIT="-o DPkg::Lock::Timeout=900"
sudo apt-get $APT_WAIT update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get $APT_WAIT install -y -qq tesseract-ocr tesseract-ocr-eng >/dev/null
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
[ "$ARM" != cuda ] && export PDF_MCP_CUDA=0

if [ "$ARM" = cuda ]; then
  phase cuda_setup
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$R/accel.txt"
  # onnxruntime-gpu 1.21 to 1.26 on PyPI is built for CUDA 12.x and cuDNN 9;
  # the same version as the locked onnxruntime keeps the engine identical.
  ORT=$(uv pip show onnxruntime | awk '/^Version:/{print $2}')
  [ -n "$ORT" ]
  uv pip uninstall -q onnxruntime
  uv pip install -q "onnxruntime-gpu==$ORT" nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 \
    nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cudnn-cu12
  uv pip list 2>/dev/null | grep -iE "^(onnxruntime|fastembed|nvidia)" >> "$R/accel.txt" || true
  # uv run would re-sync the venv and put the CPU onnxruntime back.
  export UV_NO_SYNC=1 PDF_MCP_CUDA=1
  phase cuda_check
  uv run python scripts/hwbench_warm.py --arm cuda --check-only | tee -a "$R/accel.txt"
fi

if [ "$ARM" = remote ]; then
  phase neuron_setup
  NVENV=/opt/aws_neuronx_venv_pytorch_2_9
  NPY="env PATH=$NVENV/bin:/opt/aws/neuron/bin:$PATH $NVENV/bin/python"
  EMBED_PORT=8090
  test -x "$NVENV/bin/python"
  $NPY -c "import transformers" 2>/dev/null || $NPY -m pip install -q "transformers<5"
  { /opt/aws/neuron/bin/neuron-ls || true
    $NPY -m pip list 2>/dev/null | grep -iE "^(neuron|torch|transformers|libneuronxla)" || true
  } > "$R/accel.txt" 2>&1
  phase neuron_compile
  timeout 2700 $NPY scripts/hwbench_embed_server.py compile --out "$W/neuron_model" \
    > "$R/neuron_compile.log" 2>&1
  cp "$W/neuron_model/meta.json" "$R/neuron_meta.json"
  phase neuron_serve
  nohup $NPY scripts/hwbench_embed_server.py serve --backend neuron \
    --model-dir "$W/neuron_model" --port "$EMBED_PORT" > "$R/embed_server.log" 2>&1 &
  EMBED_PID=$!
  for _ in $(seq 1 120); do
    curl -fsS -m 5 "http://127.0.0.1:$EMBED_PORT/health" > "$R/embed_health.json" 2>/dev/null && break
    kill -0 "$EMBED_PID" 2>/dev/null || break
    sleep 5
  done
  curl -fsS -m 5 "http://127.0.0.1:$EMBED_PORT/health" > "$R/embed_health.json"
  mkdir -p "$HOME/.config/pdf-mcp"
  printf '[embedding]\nbackend = "openai"\nbase_url = "http://127.0.0.1:%s/v1"\nmodel = "bge-small-en-v1.5"\n' \
    "$EMBED_PORT" > "$HOME/.config/pdf-mcp/config.toml"
  phase remote_check
  uv run python scripts/hwbench_warm.py --arm remote --check-only | tee -a "$R/accel.txt"
fi
uv run python -c "import json,sys; sys.path.insert(0,'scripts'); from bench_env import environment; print(json.dumps(environment()))" > "$R/env.json"
{ echo "machine=$MACHINE arm=$ARM nproc=$(nproc)"; lscpu; } > "$R/cpu.txt"
cat "$W"/timing/corpus/*.pdf "$W"/timing/held/*.pdf > /dev/null  # first read off a fresh EBS volume is slow

phase setup_done
phase index
run uv run python scripts/hwbench_warm.py --arm "$ARM" --label "$MACHINE" \
  --cache-dir "$W/c_timing" --out "$R/index.json" "$W/timing/corpus"

if [ "$STEPS" = all ]; then
phase recheck
run uv run python scripts/hwbench_warm.py --arm "$ARM" --label "$MACHINE" \
  --cache-dir "$W/c_timing" --out "$R/recheck.json" "$W/timing/corpus"
fi

phase latency
run uv run python scripts/hwbench_latency.py --label "$MACHINE" --cache-dir "$W/c_timing" \
  --queries "$W/queries.json" --out "$R/latency.json" "$W/timing/corpus"

if [ "$STEPS" = all ]; then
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
fi

trap - ERR
phase done
