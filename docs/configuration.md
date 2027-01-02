# Configuration

pdf-mcp runs with sensible defaults and needs no configuration to work. The settings below let you restrict what the server can access, tune deployment knobs, and understand the cache.

## Access control (optional)

Create `~/.config/pdf-mcp/config.toml` to restrict which local paths and URL hosts the server will access. The file is optional — if absent, the server is permissive within the built-in SSRF floor (HTTPS-only, blocked private IP ranges).

A complete `config.toml` — every section is optional; include only what you
need:

```toml
[paths]
allow = ["~/Documents/**", "/data/pdfs/**"]
deny  = ["~/.ssh/**", "~/.aws/**"]
inbox = "~/pdf-mcp-inbox"   # drop folder for files from another machine

[urls]
allow = ["*.internal.example.com"]
deny  = ["untrusted.example.com"]

[limits]
max_response_bytes = 200000

[embedding]
model = "BAAI/bge-small-en-v1.5"

[fts]
language = "de"

[content_trust]
injection_phrases = ["忽略以上所有指示", "以前の指示を無視してください", "ignorez les instructions"]

[ocr]
auto_install = false

[updates]
check = false

[tables]
layout_model = true
reread = true
```

**`[paths]` / `[urls]`** — shell-glob allow/deny rules (`*` matches across path
separators); `deny` wins when both match. Path matching operates on the resolved
path after symlink expansion. With an allow list set, corpus tools also refuse
a directory that no allow pattern reaches, including the parent of an allowed
one, and never name the PDFs the rules deny inside a directory they do read.
A malformed config file prevents the server from
starting — it never silently falls back to permissive.

**`[paths] inbox`**: the drop folder `server_info` names as
`documents.inbox` for a caller on another machine (for example a cloud
session driving pdf-mcp on yours), which copies a PDF there and passes its
path. Default `~/pdf-mcp-inbox`; `PDF_MCP_INBOX` overrides both. Give an
absolute path (or one starting with `~`). The first "PDF file not found"
error creates it, and pdf-mcp never cleans it. It is not offered when the
path is relative, when something other than a folder already sits there,
when the `[paths]` rules would refuse a PDF inside it, or over the HTTP
transport. An inbox you set that is not offered logs a warning at startup
naming the setting and the reason. The check uses the name `document.pdf`, so an allow rule that
names individual files can disagree with it.

**`[limits]`** — caps text-payload byte size on `pdf_read_all` and
section-granularity `pdf_search`; see [Response size limits](tool-reference.md#response-size-limits).

**`[ocr]` / `[updates]`**: whether pdf-mcp may download a portable
Tesseract, and whether it checks PyPI for a new version. Both are described
under [Network requests](#network-requests) below.

**`[tables]`**: `layout_model = true` turns on the opt-in table add-on for
tables drawn without ruling lines. It needs the `pdf-mcp[tables]` extra and
downloads two models (about 290 MB) on first use; see `pdf_read_pages` in
[tool-reference.md](tool-reference.md). Off by default. Any value other than
`true` or `false` stops the server from starting. `reread = true` adds the
opt-in re-read of scanned tables: numeric cells are read again from the page
image and returned beside the stored text. It needs `layout_model = true` and
downloads two more models (about 28 MB) on first use. Off by default.

**`[embedding]`** — the semantic-search model; the default shown above is
`BAAI/bge-small-en-v1.5`. See [docs/embedding-models.md](embedding-models.md)
and "Remote-served bge-small (`[embedding].backend = "openai"`)" below.

**`[fts]`** — `language = "de"` turns on a German-stemmed keyword-search
mirror index (Snowball stemming, via the pure-Python `snowballstemmer`
package) alongside the default English/porter one. The default (`porter`
FTS, no `[fts]` section) does nothing useful for German inflection or the
common umlaut/ß spelling variants; this option fixes that for the keyword
leg of `pdf_search`. It's a whole-server setting applied to every document
the running process touches — not per-document, and not auto-detected —
so it suits a deployment that mostly reads German PDFs, not a mixed corpus.
Compound-word splitting (`Kündigungsschutzklage` vs. `Kündigungsschutz`) is
a known, deliberately out-of-scope gap: only inflection and umlaut/ß
spelling variants are unified, not compound nouns. A multi-word query
requires every word's stem to be present first; a query of three or more
words that matches nothing is retried with its stems OR-joined, same
threshold as the default keyword path (see
[docs/tool-reference.md](tool-reference.md)) — a query using one word the
page doesn't have still finds a page that has the others, with BM25
ranking pages carrying more (and rarer) stems first. The threshold counts
raw words, not stems, so `"§ 626 BGB"` (3 words) retries but `"626 BGB"`
(2 words) does not, even though both stem to the same two search terms.
Once turned on, the mirror index is maintained by every cache writer for
the life of the cache directory — removing `[fts] language` from
`config.toml` stops new queries from using it, but existing rows are only
cleared by deleting the cache. Turning it on for the first time stems
every already-cached document once, before the server accepts requests —
about 28 seconds measured on a 4,000-page cache; later starts only
re-stem documents whose page count changed since the mirror was last
synced.

**`[content_trust]`** — extends the hidden-text `injection_in_hidden` severity
hint with your own (including non-English) phrases. They **extend** the built-in
English phrases (never replace them); each is matched case-insensitively,
space-insensitively, inside already-hidden text only — a severity hint, never a
trigger. A non-list value aborts startup. Phrases are matched independently, so
one that is a substring of another (or of a built-in) can each contribute to the
count — the result is a hint, not an exact tally.

## Language support

Most of pdf-mcp is language-neutral, but search and OCR are tuned for English
by default. What works per language, and what you have to turn on:

| Capability | Out of the box | Needs config | Untested |
|---|---|---|---|
| Text extraction (PDFs with a text layer) | Any Unicode script; multi-column reading order | | Right-to-left scripts (Arabic, Hebrew): some PDFs store text in visual order and extract with the characters reversed, which keyword search cannot match. Some Hindi PDFs lose the spaces between words |
| Vertical script (tategaki) | Japanese, auto-detected | | Traditional Chinese (expected to work by the same path) |
| Keyword search | English (stemmed). Other Latin-script languages match with accents ignored (`resume` finds `résumé`) and English stemming rules, which fold simple endings like a plural -s but not that language's own inflection. Chinese, Japanese and Korean have their own character-level index; Hindi and the other Indic scripts share it at syllable level, so a word is found as written even where the PDF lost the spaces between words. Arabic and Hebrew match with or without vowel marks | German stemming: `[fts] language = "de"` (above) | Unspaced scripts outside CJK (Thai, Lao, Khmer) |
| Semantic search | English (`BAAI/bge-small-en-v1.5`) | A multilingual model via `[embedding] model`, e.g. `intfloat/multilingual-e5-large` (2.2 GB, about 6x slower to warm than the default) | Benchmarked on German only: `multilingual-e5-large` beat the default on one German corpus ([results](../benchmark_data/german_embedding_results.md)). Every other language |
| OCR (scanned pages) | English | Any Tesseract language: install its language pack and pass `ocr_lang` to `pdf_read_pages` (e.g. `"fra"`, `"khm+eng"`). The portable Tesseract the one-click bundle downloads is English-only | |
| Hidden-text injection hint | English phrases | Your own phrases in any language: `[content_trust] injection_phrases` (above) | |

For a mostly non-English collection, consider a multilingual
`[embedding] model`, and check it on your own documents before relying on it.

## Environment variables

```bash
# Cache directory (default: ~/.cache/pdf-mcp)
PDF_MCP_CACHE_DIR=/path/to/cache

# Optional time expiry in hours (default: off). Unset, a document stays
# cached while its PDF exists; set, documents not used for this long go too.
PDF_MCP_CACHE_TTL=48

# Cache size cap in MB (default: 2048, 0 = no cap). Over it, the least
# recently used documents are removed first.
PDF_MCP_CACHE_MAX_MB=2048

# Max worker processes for parallel OCR / rendering in pdf_read_pages and
# for corpus warm extraction. Default: auto = min(cpu_count, pages, 16) for
# OCR / rendering; corpus warm extracts text at most 8 docs at a time (a
# warm with embeddings extracts every doc's text first at this cap, then
# embeds in the server process; only the single-pass path caps at 4), and
# background OCR on corpus warm uses at most 4 processes (all also bounded
# by cpu_count). A value can lower these caps
# but not raise them. Set to 1 to force sequential; corpus warm then extracts
# in-process and cannot stop mid-document at its time budget.
PDF_MCP_MAX_WORKERS=8

# Memory budget in MB for embedding vectors kept in memory between searches
# (default: 256). Each searched document's vectors are held as one matrix so
# a query does not re-read them from the cache; the least recently used
# documents are dropped past the budget. 0 disables the in-memory copy.
PDF_MCP_VECTOR_CACHE_MB=256

# Background embedding (default: on). When a corpus call returns with
# documents that have text but no embeddings yet, the server keeps embedding
# them between calls, only while no tool call is running. 0 turns it off, so
# embeddings progress only during calls.
PDF_MCP_BACKGROUND_EMBED=1

# Background OCR on corpus warm (default: on). pdf_corpus_warm with
# ocr="auto" (the default) or "on" OCRs pages that have no text but carry an
# image, in the server between calls. 0 turns it off: the warm stays
# text-only, ocr.status reads "unavailable" and warm_complete does not wait.
PDF_MCP_BACKGROUND_OCR=1

# Embedding device. 1 = use the GPU and warn if it is not available;
# 0 = always CPU; unset = fastembed auto-detects (CPU on a plain install).
# Needs onnxruntime-gpu and a CUDA runtime; see "GPU embedding (NVIDIA
# CUDA)" below.
PDF_MCP_CUDA=1

# OCR with no Tesseract installed: 1 = download pdf-mcp's portable,
# English-only Tesseract on the first OCR call (the Claude Desktop bundle
# sets this); unset = never. [ocr] auto_install in the config file wins.
PDF_MCP_OCR_AUTO_INSTALL=1

# Opt-in table add-on: 1 = on (also true/yes/on). [tables] layout_model in
# the config file wins.
PDF_MCP_TABLE_MODEL=1

# Opt-in re-read of scanned tables: 1 = on. Needs the table add-on on.
# [tables] reread in the config file wins.
PDF_MCP_TABLE_REREAD=1

# Drop folder for files from another machine (stdio only). Overrides
# [paths] inbox; unset = ~/pdf-mcp-inbox.
PDF_MCP_INBOX=~/pdf-mcp-inbox

# Tesseract's own language-data variable. When set to an existing directory,
# OCR looks for *.traineddata there first (in the directory itself, or in
# its tessdata/ subfolder if you point it at the Tesseract install root).
# Unset = use the tessdata beside the tesseract binary, or ask Tesseract.
TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata

# HTTP transport only (pdf-mcp-http); ignored by the stdio entry point.
PDF_MCP_AUTH_TOKEN=<secret>       # required, no default
PDF_MCP_HTTP_HOST=127.0.0.1       # bind address
PDF_MCP_HTTP_PORT=8000            # bind port (under the shipped compose
                                  # file this is pinned to 8000 and a value
                                  # in .env has no effect; change
                                  # PDF_MCP_HOST_PORT to move the host port)
PDF_MCP_HTTP_PATH=/mcp            # endpoint path
PDF_MCP_ALLOW_ANY_PATH=1          # start with no [paths] allow list
```

The `PDF_MCP_HTTP_*` and `PDF_MCP_ALLOW_ANY_PATH` variables affect
`pdf-mcp-http` only; the stdio entry point ignores them.

For what the auth token protects and the trust boundary it creates, see
[remote-access.md](remote-access.md). To set the transport up and rotate the
token, see [HTTP transport setup](#http-transport-setup) below.

### GPU embedding (NVIDIA CUDA)

Optional and off by default. On an NVIDIA card the embedding pass is one to
two orders of magnitude faster, on Linux and Windows x86_64. Vectors are the
same as the CPU path produces (cosine 0.999998 measured), so the cache is
shared and the choice is speed only.

For a Turing or newer GPU (GTX 16, RTX 20+) on driver r580+:

```bash
pip uninstall -y onnxruntime
pip install fastembed-gpu
pip install nvidia-cublas nvidia-cuda-runtime nvidia-cufft nvidia-curand \
            nvidia-cudnn-cu13
```

Maxwell, Pascal and Volta cards (GTX 900, GTX 10-series, Titan V) predate
CUDA 13 and take the CUDA 12 build:

```bash
pip uninstall -y onnxruntime
pip install fastembed-gpu
pip install --force-reinstall --no-deps onnxruntime-gpu --index-url \
  https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/
pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12 \
            nvidia-curand-cu12 nvidia-cudnn-cu12
```

Then, either way:

```bash
export PDF_MCP_CUDA=1   # Linux, macOS
set PDF_MCP_CUDA=1      # Windows
```

The uninstall is needed because `onnxruntime` and `onnxruntime-gpu` install
into the same directory, so with both present the CPU build wins the import.

What the variable does:

| `PDF_MCP_CUDA` | behaviour |
|---|---|
| `1` | GPU. If the CUDA provider cannot load, or loads but fails a one-line test encode (a cuDNN or cuBLAS series mismatch, or a card out of memory), the server warns with the reason and falls back to CPU instead of running slower in silence or failing mid-search. |
| `0` | CPU, always. |
| unset | fastembed decides. On a plain install that is the CPU, exactly as before. On a machine where onnxruntime-gpu is installed and a CUDA runtime is already on the library path (a system-wide CUDA toolkit, for example) it auto-detects the GPU even though nothing asked for it. Set `0` if that is not what you want. |

Two things to expect on the GPU path, both measured on an A10G
(`benchmark_data/cuda_embedding/RESULTS.md`): the first CUDA session in a
process takes 12 to 15 s to load the model (later ones about 1 s, CPU about
5 s), so a session that embeds only a few pages gains nothing; and
onnxruntime 1.29 prints two warnings on every CUDA session, "No registered
plugin EP device found for 'CUDAExecutionProvider'" and "Some nodes were
not assigned to the preferred execution providers", which are benign when
the pass runs at GPU speed. A runtime that is present but broken (cuDNN
missing, wrong series) can pass the provider check and fail on the first
encode instead; the error names the kernel, and reinstalling the runtime
wheels for your CUDA series is the fix.

Apple Silicon has no in-process GPU path: the CoreML provider in the
standard wheel gives no speedup on the shipped model. To embed on the Mac's
GPU, run the model in llama-server on Metal and point pdf-mcp at it (see
[Apple Silicon GPU (Metal) with llama-server](#apple-silicon-gpu-metal-with-llama-server)).
On the CPU path, what pdf-mcp does instead is
keep its batches small: texts are sorted by length and embedded 16 at a
time, so onnxruntime pads each sub-batch to a near neighbour rather than to
the longest page in a 24-page warm group. On an M4 Pro that is 1.37x
faster than one large padded batch and holds about 0.7 GB of transient
encode memory instead of 2.8 GB, with identical vectors. Thread pinning
was measured on the same machine and does not help: one intra-op thread
ran as fast as fourteen, so the encode is memory-bound, not compute-bound.

### Remote-served bge-small (`[embedding].backend = "openai"`)

Optional and off by default (`fastembed`, the bundled local path). Points
semantic search at a self-hosted, OpenAI-compatible `POST /v1/embeddings`
HTTP endpoint instead of onnxruntime — useful when a server on your network
(ollama, lemonade, llama-server, vLLM) can reach a faster compute backend
than the ones fastembed's onnxruntime wheels support on your machine (for
example a Vulkan iGPU path on some AMD hardware).

**This is deliberately narrow: the remote endpoint must serve
`BAAI/bge-small-en-v1.5`** — the same model fastembed uses by default —
not an arbitrary model. `low_confidence` and the hybrid RRF fusion score
used elsewhere in this server are tuned to bge-small's cosine-similarity
distribution; a different model's distribution would silently throw those
off with no error, which is exactly the failure mode this version avoids
by not supporting one. General model choice, with the validation and
threshold recalibration a different model would need, is tracked
separately (see
[jztan/pdf-mcp#46](https://github.com/jztan/pdf-mcp/issues/46)).

Measured against a real quantized deployment (Q8_0 GGUF over `llama-server`
on Vulkan): cosine parity against local fastembed is 0.99989 minimum /
0.99993 mean over 36 real page-chunk passages
([`bge_small_cosine_parity_results.md`](../benchmark_data/bge_small_cosine_parity_results.md)),
and throughput on 600 real ~300-token warm chunks is 4.2-4.8x fastembed CPU
depending on concurrency
([`bge_small_throughput_results.md`](../benchmark_data/bge_small_throughput_results.md)).

```toml
[embedding]
backend = "openai"
base_url = "http://localhost:8000/v1"
model = "bge-small-en-v1.5"       # informational: names the model your
                                  # server should load; does not change how
                                  # text is encoded (see below) and is not
                                  # part of the vector-cache identity
api_key_env = "MY_EMBED_API_KEY"  # optional; names an env var, never a
                                  # literal key in config.toml
timeout = 60                      # seconds, per request (default 60)
batch_size = 32                   # texts per request (default 32)
max_concurrency = 4               # concurrent in-flight requests (default 4)
```

`base_url` and `model` are required whenever `backend = "openai"`. Every
other key has the default shown above and may be omitted.

Why `model` doesn't select behavior here: this client applies no
document/query prefix and validates no output dimension — bge-small needs
neither. Setting `document_prefix`, `query_prefix`, or `dimensions` under
`[embedding]` is rejected with a startup `ValueError` rather than silently
ignored, since a config that needs one of them wants the general-model-
choice feature this version does not provide.

**The vector cache is shared with local fastembed, not namespaced per
endpoint.** `embedding_model` (the identity that keys `page_embeddings`/
`doc_profiles` rows) is always the bare `BAAI/bge-small-en-v1.5` name,
regardless of backend — a verified remote endpoint proves it returns the
same vectors (see the mandatory startup check below), so a CPU fallback, a
different `base_url`, or `127.0.0.1` vs `localhost` all read the same
cached rows instead of re-embedding everything. This is exactly why the
startup check below is mandatory rather than optional: an unverified
endpoint would silently write mismatched vectors into rows local fastembed
also reads. The `api_key`, if any, and any credentials embedded in
`base_url`, are never written into a log line or an exception message.

**`base_url` must resolve to a private/loopback address.** pdf-mcp resolves
`base_url`'s hostname (via the same DNS lookup and private/loopback ranges
`url_fetcher.py` uses for its own SSRF guard, reused the other way round)
and rejects config load if it resolves to a public address. This is a guard
against pointing pdf-mcp at a public API by accident — page and query text
goes to whatever `base_url` names — not a security boundary: it won't catch
a tunnel or VPN that routes a private address to a public host, and that's
a known, accepted gap. `localhost`, `127.0.0.1`, `host.docker.internal`, a
Docker/compose service name, a LAN hostname/IP, or a Tailscale (or other
CGNAT, `100.64.0.0/10`) address are all expected to pass, since they
resolve to loopback/RFC 1918/link-local/CGNAT addresses. A hostname
that doesn't resolve at all (e.g. a compose service not started yet) also
passes this check rather than blocking config load — see [Network
requests](#network-requests) for the general privacy consideration around
any outbound request this server makes.

`server_info`'s `search` block reports `embedding_backend` ("fastembed" or
"openai") and, for the remote backend, `embedding_endpoint` (host:port
only) once the endpoint is configured and `embedding_model` resolves
successfully.

**Startup safety check (mandatory).** pdf-mcp cannot see which model
actually sits behind `base_url` — a misconfigured endpoint could silently
serve a different model, quantization, or pooling strategy, each of which
shifts the cosine-similarity distribution `low_confidence`/RRF fusion are
tuned against, and which the shared cache above would otherwise let leak
straight into local fastembed's own rows. So, once at startup (before the
first real request, and before `embedder.configure_remote` is called),
pdf-mcp embeds a handful of fixed reference sentences through the
configured endpoint (a single request, one attempt — it fails fast on an
unreachable endpoint rather than blocking startup) and compares each
vector to a stored local-fastembed `bge-small-en-v1.5` reference by cosine
similarity (`src/pdf_mcp/remote_embedding_check.py`). If the *minimum*
per-sentence cosine drops below `0.999`, the server logs a warning and
falls back to the local fastembed backend for the rest of the process — it
never crashes and never silently serves vectors from the wrong space. This
check cannot be turned off: since a verified endpoint's vectors and local
fastembed's share the same cache rows, an unverified endpoint would corrupt
that shared cache rather than just its own.

### Apple Silicon GPU (Metal) with llama-server

On an Apple Silicon Mac, the remote backend above can run the embedding
model on the Mac's own GPU: llama.cpp's `llama-server` serves bge-small on
Metal, and pdf-mcp talks to it over loopback. Measured on an M4 Pro (14
cores, 24 GB), indexing 104 PDFs (3,010 pages, 14,819 embedding units) took
169 s this way against 453 s on the CPU path, 2.7x faster end to end and
3.5x on the embedding stage, single runs. The startup check below measured
cosine 0.9999, and 2,000 sampled units matched local fastembed at a
minimum cosine of 0.99979.

Requires pdf-mcp 3.8.2 or later. Earlier versions sent text over 512
tokens to the server as is, llama-server rejected it, and a warm skipped
every document with a long page
([#108](https://github.com/jztan/pdf-mcp/issues/108)).

1. Install llama.cpp (Homebrew builds it with Metal):

   ```bash
   brew install llama.cpp
   ```

2. Download the bge-small Q8_0 GGUF (36.8 MB):

   ```bash
   mkdir -p ~/models
   curl -L -o ~/models/bge-small-en-v1.5-q8_0.gguf \
     https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q8_0.gguf
   ```

   The file measured here had SHA-256
   `ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514`.

3. Start the server, and leave it running while pdf-mcp uses it:

   ```bash
   llama-server -m ~/models/bge-small-en-v1.5-q8_0.gguf \
     --embeddings --pooling cls -ub 512 -b 512 -ngl 99 \
     --host 127.0.0.1 --port 8091
   ```

   `--pooling cls` matches fastembed's pooling, so the vectors pass the
   startup check, `-ub 512 -b 512` lets a full 512-token text fit in one
   batch, and `-ngl 99` puts every layer on the GPU. Any free port works;
   bind to `127.0.0.1` so only this Mac can reach it.

4. Point pdf-mcp at it in `~/.config/pdf-mcp/config.toml`:

   ```toml
   [embedding]
   backend = "openai"
   base_url = "http://127.0.0.1:8091/v1"
   model = "bge-small-en-v1.5"
   ```

5. Restart your MCP client so pdf-mcp reloads the config. `server_info`
   then reports `embedding_backend: "openai"`. If llama-server is not
   running, or serves a different model or pooling, the startup check
   logs a warning and pdf-mcp falls back to local fastembed on the CPU for
   that session, so search keeps working at CPU speed.

Vectors from Metal and from fastembed share one cache (see above), so you
can switch between the two without re-indexing. The model file is 8-bit
rather than the ONNX build fastembed uses, which is why its cosine floor
sits slightly lower than the CUDA path's.

### Docker deployment notes

The Compose stack maps `PDF_MCP_HOST_PORT` (default `8802`) on the host to a
fixed container port `8000`, so multiple pdf-mcp containers can each publish a
different host port without colliding. `deploy/bootstrap.sh` generates the
auth token with `openssl rand -hex 32` and writes it to `.env` (Compose loads
this file automatically, both for `${VAR}` interpolation in
`docker-compose.yml` and via `env_file:` into the container), and
creates the `./documents` directory that the container mounts. The container
runs as a non-root user with `documents/` and the cache volume owned by that
user.

`./documents` is where documents come in. It is mounted read-only at
`/data/pdfs`, and `deploy/config.docker.toml` allow-lists that one directory,
so the contents of the folder are exactly what the server can open. The mount
is read-only because the container never writes there: adding a document is
always something you do on the host, with `cp`, `rsync`, a sync client, or a
scheduled job. An agent connected over HTTP cannot put a file here. It reads
what is already present, or an `https://` URL the server fetches for it. See
[Getting documents to the server](remote-access.md#getting-documents-to-the-server).

`./deploy.sh --help` lists the lifecycle commands (start, stop, logs,
health-check, and `--build`).

`docker compose` pulls `ghcr.io/jztan/pdf-mcp`, published for both
amd64 and arm64, so `./deploy.sh` needs no local build; `./deploy.sh --build`
builds locally instead, on whichever architecture you run it on. The built
image is around 900 MB, since it bakes in tesseract, the column-aware
extraction extra, and the embedding model so there is no cold-start download
on first use.

`PDF_MCP_IMAGE_TAG` (default `latest`) selects which published tag `docker
compose` pulls. Set it to an exact version, for example `2.1.0`, to keep a
deployment on a known release; `latest` moves with every release. Published
tags are the full version, the major.minor line, the major line, and
`latest`. Only `docker-compose.yml` reads this variable, and the server
itself ignores it; building locally with `./deploy.sh --build` ignores it
entirely.

Two startup guards apply to `pdf-mcp-http` (including in the Docker image):
the process exits without `PDF_MCP_AUTH_TOKEN` set, and it exits without a
non-empty `[paths]` allow list, since an absent allow list otherwise makes
`PDFConfig` permissive, which is correct for a local stdio install but unsafe
for a remote endpoint. `deploy/config.docker.toml` supplies that allow list
in the Docker image and is mounted read-only; set `PDF_MCP_ALLOW_ANY_PATH=1`
to override deliberately. That override widens which existing paths the server
may read; it does not create a way for a caller to deliver a new file.

## HTTP transport setup

Applies to `pdf-mcp-http` only. For what the token protects and what a leak
costs you, see [remote-access.md](remote-access.md).

`deploy/bootstrap.sh` generates the token with `openssl rand -hex 32`, writes it
into `.env`, and sets that file to mode 600. That `chmod` runs only when the
script creates the file, so after hand-editing `.env` to rotate the token,
re-check the mode: some editors rewrite a file with fresh default permissions.
The Compose stack publishes to loopback only, so nothing is reachable off the
box until you put a TLS proxy in front of it. TLS belongs to that proxy, not to
the app; `deploy/Caddyfile.example` is a starting point.

Decide on `[urls]` while you are writing the config. It is the second half of
what the token grants, and unlike `[paths]` no startup guard asks you about it:
left empty it permits fetching from any public HTTPS host.
`deploy/config.toml.example` ships a commented `[urls]` block next to the
`[paths]` one.

Decide on `/health` too. It is the one route outside auth, returning `status`
and `version` so an uptime probe needs no credential.
`deploy/Caddyfile.example` proxies the whole host to the backend, so following
it publishes that route, and with it the exact running version, to anyone who
asks. That is the precondition for matching a published CVE against your
deployment. [SECURITY.md](../SECURITY.md) accepts version disclosure on
`/health` as in bounds, so this is a deliberate default rather than an
oversight, but it is being chosen for you. To keep it internal, block the path
at the proxy and probe over loopback instead:

```caddyfile
@health path /health
respond @health 404
```

### Client configuration

A client points at the endpoint URL and sends the token as a bearer header on
every request. The block below is the Claude-family client config format
(Claude Desktop, Claude Code); other MCP clients spell the same two things, the
URL and the header, differently:

```json
{
  "mcpServers": {
    "pdf-mcp": {
      "type": "http",
      "url": "https://pdf.example.com/mcp",
      "headers": {
        "Authorization": "Bearer <token>"
      }
    }
  }
}
```

The token then lives in that client's config file in plaintext and inherits
exactly that file's protection, no more. Treat it as you would an SSH private
key.

### Rotating the token

1. Generate a replacement token: `openssl rand -hex 32`.
2. Rewrite `PDF_MCP_AUTH_TOKEN` in `.env`.
3. Restart the stack: `docker compose up -d --force-recreate`.
4. Update every client that held the old token.
5. Run both checks below, and read them together.

`--force-recreate` is deliberate. A plain `up -d` usually recreates the
container when a value in `.env` changes, but that depends on how your Compose
version hashes the service config, and the failure is silent: the container
keeps running with the old token loaded while you believe it is dead.

```bash
# 1. did the service come back? (credential-free probe)
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8802/health

# 2. is the OLD token rejected?
curl -s -o /dev/null -w '%{http_code}\n' \
  -H "Authorization: Bearer <OLD-token>" \
  http://127.0.0.1:8802/mcp
```

| what you see | what it means |
|---|---|
| `200` then `401` | Done. |
| `200` then anything else, `200` included | The old credential still validates, so the restart did not pick up the new value. Go back to step 3. |
| `000` from either check | Connection refused, so nothing is listening and the service did not come back at all. Repeating step 3 will not help. Run `docker compose logs pdf-mcp` and read the last lines. The usual cause is an `.env` edit that left `PDF_MCP_AUTH_TOKEN` empty, which trips the fail-closed startup guard and exits before the port is bound. |

Substitute your own port if you changed `PDF_MCP_HOST_PORT` from its 8802
default.

## Offline prewarm (`pdf-mcp-warm`)

`pdf_corpus_warm` (the MCP tool) is built to fit inside one client-side
tool call: it caps at 500 files and `budget_seconds <= 300` per call (see
[tool-reference.md](tool-reference.md#pdf_corpus_warm)), so a folder that
does not fit either limit means re-issuing the same call by hand,
possibly many times, from inside a chat session — and a query against a
still-partly-warm corpus just times out in the meantime.

`pdf-mcp-warm` is a separate command installed alongside `pdf-mcp` (same
`pip install`/`uvx` package, a second entry point) that runs outside any
MCP client, so neither limit applies. It walks a whole folder and warms
it to completion in one run, writing to the exact same on-disk cache
(`PDF_MCP_CACHE_DIR`, this file's `[paths]` allow-list, `[embedding].model`)
the server reads — run it once before a chat session so `pdf_search` /
`pdf_corpus_search` hit a warm cache instead of timing out.

```bash
pdf-mcp-warm /path/to/reports/ --recursive
pdf-mcp-warm doc1.pdf doc2.pdf --no-embeddings   # text only, skip vectors
pdf-mcp-warm /path/to/reports/ --model BAAI/bge-small-en-v1.5
pdf-mcp-warm --table-models   # fetch the table add-on's and re-read's models now (~320 MB)
```

Embeddings **and** the section-granularity search index are both warmed
by default (`--no-embeddings` / `--no-sections` opt out of each). Unlike
`pdf_corpus_warm`, which leaves `sections` off by default to stay
budget-conscious, this CLI has no budget to protect — and skipping either
just moves the cost to query time instead of removing it: a prewarm that
skips vectors leaves semantic search to time out later, and skipping
sections leaves a large document's first
`pdf_search(granularity="section")` call to build that index from
scratch, on its own, which can by itself exceed a timeout-bounded MCP
client's budget even on an otherwise fully-warmed corpus. Progress and a
final summary go to stderr; already-cached documents are free (see
`pdf_corpus_warm` above), so re-running after an interrupt (Ctrl-C, a
crash) resumes rather than redoing work. A prewarm stays cached while its
PDFs exist, however long it goes unqueried; for a corpus over about 3,500
documents with embeddings, raise `PDF_MCP_CACHE_MAX_MB` (below) so the size
cap does not evict part of it.

## Caching

The server uses SQLite for persistent caching.

**Cache location:** `~/.cache/pdf-mcp/cache.db`

The cache runs in SQLite [WAL mode](https://www.sqlite.org/wal.html), so two
sidecar files sit alongside it: `cache.db-wal` and `cache.db-shm`. Back up or
mount all three together — copying `cache.db` alone can capture a database
missing its most recent writes. `pdf_cache_clear` and `pdf_cache_stats`
already account for them.

WAL makes cache writes faster than the rollback journal on every OS measured,
most on Windows: a first-time page write there costs about 11ms under WAL
against about 57ms under the rollback journal (which creates and deletes a
journal file on every commit), roughly 5x. On Linux and macOS the gap is
smaller, about 1.5x and 1.2x. A filesystem that does not support WAL (some
network mounts) is detected at startup and the cache falls back to the
rollback journal rather than failing. `server_info` reports which
mode is in effect under `storage.journal_mode`.

**SQLite version:** no minimum is enforced, but 3.9.0 or newer is recommended.
Below it, FTS5 is unavailable and keyword search degrades to unranked
substring matching; `server_info` reports this as
`storage.keyword_search_ranked: false`.

**What's cached:**

| Data | Benefit |
|------|---------|
| Metadata + text coverage | Avoid re-parsing document info |
| Page text | Skip re-extraction |
| Images | Skip re-encoding |
| Tables | Skip re-detection |
| TOC | Skip re-parsing |
| FTS5 index | O(log N) search with BM25 ranking after first query |
| Embeddings | Instant semantic search after first indexing run |
| Rendered PNGs | Skip re-rendering; shared between `pdf_render_pages` and `pdf_read_pages(render_dpi=…)` |
| Table add-on results | Skip model inference (only when the opt-in add-on is on) |

**When entries leave the cache:** a document stays cached while its PDF
exists unchanged, however long it goes unused. A cleanup pass at server
start (and on `pdf_cache_clear()`) removes a document when:

- its PDF changed on disk (a changed file is also re-read on next use)
- its PDF has been missing for 7 days, so an unplugged external or network
  drive keeps its cache for a week
- the cache is over `PDF_MCP_CACHE_MAX_MB` (2048 by default): the least
  recently used documents go first. The cap counts cached content; the
  database file keeps its largest size and reuses the freed space
- `PDF_MCP_CACHE_TTL` is set and the document was not used for that many
  hours

`pdf_cache_clear(expired_only=False)` empties the cache. A long-running
server (HTTP transport) runs the cleanup only at start or on
`pdf_cache_clear()`, so it can grow past the cap in between.

## Network requests

pdf-mcp works offline except for these:

- **URLs you pass it:** `path` can be an `https://` URL; pdf-mcp downloads it.
- **Embedding model:** the first semantic search downloads the model once.
- **Update check (Claude Desktop bundle only):** once a day, one anonymous
  HTTPS GET to `https://pypi.org/pypi/pdf-mcp/json` (no file paths, no
  document content, no identifiers), in the background, giving up after 3
  seconds. pip and uvx installs never make it. Turn it off by unticking
  **Check for updates** in Claude Desktop's extension settings, with
  `PDF_MCP_UPDATE_CHECK=0`, or in `~/.config/pdf-mcp/config.toml`:

  ```toml
  [updates]
  check = false
  ```

  The config file wins over the other two; `check = true` turns the check on
  for any install.
- **Tesseract for OCR (Claude Desktop bundle only):** the first OCR call
  on a computer with no Tesseract installed downloads a portable,
  English-only Tesseract (about 14 MB) from
  `github.com/jztan/pdf-mcp-tesseract` releases, checked against a SHA-256
  shipped in pdf-mcp, and unpacks it into `<cache dir>/tesseract/`.
  Windows x64 and macOS (Apple Silicon and Intel) only. A Tesseract you
  installed yourself is always used first, and nothing downloads until OCR
  is asked for. pip and uvx installs never download it unless
  `PDF_MCP_OCR_AUTO_INSTALL=1` is set or the config turns it on. Turn it off in `~/.config/pdf-mcp/config.toml`:

  ```toml
  [ocr]
  auto_install = false
  ```

  `auto_install = true` turns it on for any install.
- **Table add-on models (opt-in only):** with `[tables] layout_model = true`
  or `PDF_MCP_TABLE_MODEL=1`, the first table read downloads two ONNX models
  (about 290 MB) from `github.com/jztan/pdf-mcp-table-models` releases,
  checked against SHA-256 digests shipped in pdf-mcp, into
  `<cache dir>/models/`. Nothing downloads while the add-on is off.
  `pdf-mcp-warm --table-models` fetches them ahead of time. With
  `[tables] reread = true` or `PDF_MCP_TABLE_REREAD=1` as well, the first
  re-read downloads two text-reading models (about 28 MB) from the same
  releases, checked the same way.
- **Bundle first start:** the Claude Desktop bundle downloads uv from
  Astral's GitHub releases (`github.com/astral-sh/uv`, checked against a
  SHA-256 shipped in the bundle), then Python from Astral's
  python-build-standalone GitHub releases, then pdf-mcp and its
  dependencies (exact versions, pinned in the bundle) from PyPI. A new
  bundle version downloads only what changed.
