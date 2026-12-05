"""
Thin wrapper around fastembed (local) and remote_embedder (an OpenAI-
compatible HTTP endpoint serving bge-small-en-v1.5 remotely) for lazy model
loading and text embedding.

The embedding model is loaded once per process (singleton). If the configured
model name changes mid-process, the singleton reloads automatically.
fastembed is an optional dependency; calling encode() when it is not installed
raises ImportError with an actionable install hint.

Backend selection is by whether a RemoteSpec is currently registered
(`configure_remote()`), NOT by `model_name` -- PDFConfig.embedding_model
always returns the bare fastembed identity ("BAAI/bge-small-en-v1.5")
regardless of backend, precisely so a verified remote endpoint shares the
same vector-cache rows as local fastembed (see PDFConfig.embedding_model's
docstring). `configure_remote()` registers the RemoteSpec (base_url,
api_key, ...) the remote path needs -- call it once per process, right
after resolving PDFConfig (and after the startup safety check decides
whether the endpoint is trustworthy), before any
encode()/encode_query()/check_available() call. `_core.py` does this at its
PDFConfig call site; every other call site (corpus.py, the `_embed`
closures in `tools/corpus_tools.py`, tests that stub
`model_name="fake-model"`) is unchanged by this backend's existence.

Note: _get_model (and the module-level _remote_spec below) is not
thread-safe. This is intentional — FastMCP uses asyncio with a single thread
for STDIO transport, so concurrent access cannot occur in normal operation.

check_available() never makes a network call when a remote backend is
registered: it is called inside `except Exception: pass` in `_core.py`'s
startup capability probe, so a network probe there would silently demote a
temporarily-down endpoint to keyword-only search rather than fail at the
point of actual use.
"""

from __future__ import annotations

from typing import Any

from .concurrency import yield_pdf_access
from .remote_embedder import RemoteSpec

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# Module-level singleton. None until the first encode() call.
_model: Any = None
_model_name_loaded: str | None = None

# The RemoteSpec for the current process's "openai:" backend, if any. See
# configure_remote() below.
_remote_spec: "RemoteSpec | None" = None


def configure_remote(spec: "RemoteSpec | None") -> None:
    """Register the RemoteSpec that switches encode()/encode_query() to the
    remote backend, or clear it (pass None) to switch back to fastembed.

    Mirrors _model/_model_name_loaded in being process-global, single-
    active-config state: there is one embedding configuration per process,
    same as today's single fastembed singleton. This is the only thing that
    turns the remote path on or off -- see the module docstring for why
    `model_name` no longer carries that signal.
    """
    global _remote_spec
    _remote_spec = spec


def check_available(model_name: str) -> None:
    """
    Raise ImportError (fastembed missing) or ValueError (unknown fastembed
    model name).

    Call this before running semantic search to surface config errors
    before any expensive PDF work begins. When a remote backend is
    registered (`configure_remote`), this is a no-op -- OFFLINE ONLY, see
    the module docstring for why no network probe happens here; `model_name`
    is only consulted for the fastembed backend, since it always names a
    real fastembed model regardless of which backend is active.
    """
    if _remote_spec is not None:
        return
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise ImportError(
            "pdf_search semantic mode requires the 'fastembed' package. "
            "It ships with the default install; restore it with: "
            "pip install fastembed"
        ) from exc
    supported = {m["model"] for m in TextEmbedding.list_supported_models()}
    if model_name not in supported:
        names = ", ".join(sorted(supported))
        raise ValueError(
            f"Unknown embedding model '{model_name}'. "
            f"Supported fastembed models: {names}"
        )


_CUDA_ON = {"1", "true", "yes", "on"}
_CUDA_OFF = {"0", "false", "no", "off"}


def _cuda_setting() -> str | None:
    """What PDF_MCP_CUDA asks for: "on", "off", or None when unset/unknown.

    Unset leaves the choice to fastembed, whose default is auto-detect:
    CPU on a plain install, but the GPU on a machine where onnxruntime-gpu
    and a CUDA runtime are both reachable (a system-wide CUDA toolkit on
    the library path is enough; measured on an AWS Deep Learning AMI,
    benchmark_data/cuda_embedding/RESULTS.md). "off" is the only spelling
    that guarantees the CPU path on such a machine.
    """
    import os

    value = os.environ.get("PDF_MCP_CUDA", "").strip().lower()
    if value in _CUDA_ON:
        return "on"
    if value in _CUDA_OFF:
        return "off"
    return None


def _cuda_requested() -> bool:
    """True when PDF_MCP_CUDA asks for the GPU."""
    return _cuda_setting() == "on"


def _preload_cuda_runtime() -> None:
    """Make the CUDA runtime from the nvidia wheels loadable.

    onnxruntime-gpu ships the CUDA provider but not the runtime it links
    against. The pip wheels put that runtime under site-packages/nvidia/, which
    neither loader searches by default, so the provider fails to resolve its
    dependencies and onnxruntime falls back to the CPU - correct answers, far
    slower, and nothing in the output says why.

    Both platforms need help and they need different help. Windows takes the
    directories: PATH as well as add_dll_directory, because the NVIDIA DLLs
    depend on each other and that chain is resolved by the default search
    order. Linux cannot be helped by a directory at all - LD_LIBRARY_PATH is
    read by the dynamic loader before the interpreter starts - so the libraries
    are opened by hand with RTLD_GLOBAL, which puts them in the process where
    the provider will find them.

    Only called when CUDA was requested, and silent when the wheels are absent.
    """
    import glob
    import os
    import sys
    import sysconfig

    # Searched recursively because the layout is not stable across CUDA
    # series: the 12 wheels put DLLs in nvidia/<component>/bin, the 13 ones in
    # nvidia/cu13/bin/<arch>. Globbing one level found the CUDA 12 files and
    # silently missed the CUDA 13 ones, which reads as a machine without a GPU.
    base = os.path.join(sysconfig.get_paths()["purelib"], "nvidia")
    if sys.platform == "win32":
        found = glob.glob(os.path.join(base, "**", "*.dll"), recursive=True)
        dirs = sorted({os.path.dirname(dll) for dll in found})
        if not dirs:
            return
        joined = os.pathsep.join(dirs)
        os.environ["PATH"] = joined + os.pathsep + os.environ["PATH"]
        for directory in dirs:
            os.add_dll_directory(directory)
        return

    import ctypes

    libs = glob.glob(os.path.join(base, "**", "*.so.*"), recursive=True)

    # libcublasLt before libcublas, and both before everything else. Taken from
    # PyTorch's _preload_cuda_deps, which documents why: libcublas resolves
    # libcublasLt through its own RUNPATH, so on a host that also has a
    # system-wide CUDA it can bind to a different version and fail later with
    # missing symbols. Loading the wheel's copy first settles it. Alphabetical
    # order puts them the wrong way round.
    def first(path: str) -> tuple[int, str]:
        name = os.path.basename(path)
        if name.startswith("libcublasLt."):
            return (0, name)
        if name.startswith("libcublas."):
            return (1, name)
        return (2, name)

    for lib in sorted(libs, key=first):
        try:
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            # One unloadable library is not fatal: the provider needs a subset,
            # and which subset depends on the build. If it turns out to need
            # this one, the caller's provider check reports it.
            continue


def _providers(model: Any) -> list[str]:
    """Execution providers the loaded session got, or [] if unreadable."""
    session = getattr(getattr(model, "model", model), "model", None)
    if session is None:
        return []
    try:
        return list(session.get_providers())
    except Exception:  # pragma: no cover - defensive
        return []


def _cuda_model(model_name: str, embedding_cls: Any) -> Any:
    """A CUDA-backed embedder, or None with a warning saying why not.

    The warning is the reason this is not a bare try/except. onnxruntime falls
    back to CPU by design when the provider cannot load, and the vectors it
    then produces are correct - so nothing downstream can tell, and the only
    symptom is a wall clock. A silent 400x is worse than a failure.
    """
    import warnings

    _preload_cuda_runtime()
    try:
        candidate = embedding_cls(model_name, cuda=True, device_ids=[0])
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed
        warnings.warn(
            f"PDF_MCP_CUDA is set but the CUDA session failed ({exc!r}); using CPU.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None
    if "CUDAExecutionProvider" in _providers(candidate):
        # get_providers() lists what registered, not what will run. A cuDNN or
        # cuBLAS series mismatch, a missing libcudnn, or a card with no free
        # memory all build a session that names CUDA and then raise on the
        # first batch, which would land inside a user's search with no CPU
        # fallback left. One short encode here surfaces it while falling back
        # is still possible. embed() is lazy, so the list() is what runs it.
        try:
            list(candidate.embed(["cuda probe"]))
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            warnings.warn(
                "PDF_MCP_CUDA is set and onnxruntime loaded the CUDA provider, "
                f"but a test encode on it failed ({exc!r}); using CPU. Usually "
                "the installed cuDNN or cuBLAS is the wrong series for this "
                "onnxruntime-gpu build, or the GPU is out of memory.",
                RuntimeWarning,
                stacklevel=3,
            )
            return None
        return candidate
    # The likely causes, in the order they happen, because this is the only
    # place the environment's shape is visible. A resolver cannot check any of
    # them: two distributions share this import path, and the CUDA series a
    # machine needs depends on the card.
    warnings.warn(
        "PDF_MCP_CUDA is set but onnxruntime gave CPU, so embedding will be far "
        "slower. Usually onnxruntime is installed alongside onnxruntime-gpu and "
        "wins the shared import path, or the CUDA runtime is absent or is the "
        "wrong series for the GPU. Unset PDF_MCP_CUDA to choose CPU "
        "deliberately.",
        RuntimeWarning,
        stacklevel=3,
    )
    return None


def _get_model(model_name: str) -> Any:
    """Load embedding model on first call; reload if model_name changed.

    PDF_MCP_CUDA=1 asks for the GPU and warns if it did not get it;
    PDF_MCP_CUDA=0 pins the CPU; unset lets fastembed auto-detect, which is
    the CPU on a plain install and the same constructor call as before.
    """
    global _model, _model_name_loaded
    if _model is None or _model_name_loaded != model_name:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(
                "pdf_search semantic mode requires the 'fastembed' package. "
                "It ships with the default install; restore it with: "
                "pip install fastembed"
            ) from exc
        setting = _cuda_setting()
        model = _cuda_model(model_name, TextEmbedding) if setting == "on" else None
        if model is None:
            # cuda=False pins CPUExecutionProvider; the bare constructor
            # leaves fastembed's auto-detect in charge.
            model = (
                TextEmbedding(model_name, cuda=False)
                if setting == "off"
                else TextEmbedding(model_name)
            )
        _model = model
        _model_name_loaded = model_name
    return _model


# Sub-batch size for CPU sessions. fastembed's default (256) turns a warm
# group of ~72 units into ONE onnxruntime batch padded to its longest text;
# with 17% of real units at the 512-token cap, that is 1.88x the real tokens
# and ~2.8 GB of transient attention buffers. Sorting by length and encoding
# 16 at a time pads each batch to a near neighbour: measured 2026-09-06 on
# 778 units, 25.9 s -> 18.9 s and 2.8 GB -> 0.67 GB, vectors identical
# (what-we-tried.md section 5). A GPU wants the large batch, so CUDA
# sessions keep fastembed's default.
CPU_BATCH_SIZE = 16


def _is_cuda(model: Any) -> bool:
    return "CUDAExecutionProvider" in _providers(model)


def _embed_length_sorted(model: Any, texts: list[str], batch_size: int) -> list[Any]:
    """Embed `texts` shortest-first in `batch_size` sub-batches; return the
    vectors in the caller's order. Character length stands in for token
    length: the sort only needs neighbours to be alike, not exact.

    Yields PDF_ACCESS after each sub-batch (issue #61 follow-up): a no-op
    unless the current thread holds the lock and a call is queued behind
    it, so a cold-embed of hundreds of pages does not hold the lock for
    the whole encode. `model.embed(..., batch_size=batch_size)` yields one
    vector per input text in the same order it was given, so item i falls
    in sub-batch i // batch_size; yielding at the boundary lands right
    after that sub-batch's onnxruntime call returns.
    """
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    vecs: list[Any] = []
    for i, vec in enumerate(model.embed(sorted_texts, batch_size=batch_size)):
        vecs.append(vec)
        if (i + 1) % batch_size == 0:
            yield_pdf_access()
    out: list[Any] = [None] * len(texts)
    for i, vec in zip(order, vecs):
        out[i] = vec
    return out


def _l2_normalize(arr: Any) -> Any:
    """Shared by both backends so the `v @ query_vec == cosine` invariant
    the semantic-search paths rely on holds regardless of which encoder
    produced `arr`.
    fastembed 0.8 returns unnormalized vectors for some models (e.g.
    multilingual-e5-large, norm ~28 after its CLS->mean pooling change), and
    there is no reason to trust a remote server's output any more than
    fastembed's."""
    if arr.size == 0:
        return arr
    import numpy as np  # type: ignore[import-untyped]

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def _remote_tokenizer(model_name: str) -> Any:
    """The tokenizer local fastembed truncates `model_name` inputs with.

    Taken from the loaded fastembed model so the remote path cuts at exactly
    the token fastembed would (512 for bge-small, special tokens included).
    """
    return _get_model(model_name).model.tokenizer


def truncate_for_remote(texts: list[str], tokenizer: Any) -> list[str]:
    """Return each text as local fastembed's tokenizer sees it, cut to its limit.

    fastembed normalizes text (for bge-small: drop control characters,
    lowercase, strip accents, space out CJK) and truncates to the
    tokenizer's max length (512 tokens) before encoding. An OpenAI-compatible
    server is not required to do the same: llama-server rejects an
    over-long input with HTTP 500, and it splits words on control
    characters that fastembed deletes, so raw text cut to 512 fastembed
    tokens can still be 513+ server tokens (some PDFs extract with stray
    control characters). Each text is therefore normalized first, then an
    over-long one is cut at the end offset of the last non-special token
    the tokenizer kept. Greedy WordPiece re-tokenizes that prefix to the
    same tokens, so the server embeds the input fastembed does.
    """
    normalizer = tokenizer.normalizer
    if normalizer is not None:
        texts = [normalizer.normalize_str(t) for t in texts]
    out: list[str] = []
    for text, enc in zip(texts, tokenizer.encode_batch(texts)):
        if not enc.overflowing:
            out.append(text)
            continue
        ends = [
            end
            for (_, end), special in zip(enc.offsets, enc.special_tokens_mask)
            if not special
        ]
        out.append(text[: ends[-1]] if ends else text)
    return out


def _encode_remote(texts: list[str], model_name: str = DEFAULT_MODEL) -> Any:
    import numpy as np  # type: ignore[import-untyped]

    if not texts:
        return np.empty((0,), dtype=np.float32)
    if _remote_spec is None:
        raise ValueError(
            "_encode_remote() called with no remote backend registered -- "
            "configure_remote() must be called after resolving PDFConfig "
            "before this runs"
        )
    from . import remote_embedder

    texts = truncate_for_remote(texts, _remote_tokenizer(model_name))
    arr = remote_embedder.encode(texts, _remote_spec)
    return _l2_normalize(arr)


def encode(texts: list[str], model_name: str) -> Any:
    """
    Encode a list of texts into embedding vectors.

    Returns an ndarray of shape (N, D), dtype float32, L2-normalized so that
    a dot product equals cosine similarity. We normalize here rather than rely
    on the model/server: fastembed 0.8 returns unnormalized vectors for some
    models (e.g. multilingual-e5-large, norm ~28 after its CLS->mean pooling
    change), which would otherwise break semantic scoring in the search and
    corpus tools.

    `model_name` is the identity string from PDFConfig.embedding_model --
    always the bare fastembed model name, even when the remote backend is
    active (see the module docstring). Routing is instead by whether a
    RemoteSpec is currently registered via configure_remote(): if so, this
    delegates to remote_embedder using that spec and `model_name` is
    ignored; otherwise it is a fastembed model name, exactly as before this
    backend existed.
    """
    import numpy as np  # type: ignore[import-untyped]

    if not texts:
        return np.empty((0,), dtype=np.float32)
    if _remote_spec is not None:
        return _encode_remote(texts, model_name)
    model = _get_model(model_name)
    if _is_cuda(model):
        vecs = list(model.embed(texts))
    else:
        vecs = _embed_length_sorted(model, texts, CPU_BATCH_SIZE)
    arr = np.array(vecs, dtype=np.float32)
    return _l2_normalize(arr)


def encode_query(text: str, model_name: str) -> Any:
    """
    Encode a single query string.

    Returns an ndarray of shape (D,), dtype float32.

    # TODO(model-choice, see issue #46): this is the plug-in point for an
    # asymmetric query prefix (e.g. nomic's "search_query:" vs
    # "search_document:") once a remote identity can name an arbitrary
    # model -- bge-small-en-v1.5, the only model this version serves
    # remotely, uses no such prefix, so `encode` and `encode_query` are
    # identical here for both backends.
    """
    if _remote_spec is not None:
        return _encode_remote([text], model_name)[0]
    return encode([text], model_name)[0]
