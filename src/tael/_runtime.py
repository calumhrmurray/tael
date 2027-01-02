"""Portable runtime helpers (CPU thread count, JAX GPU detection, atomic XLA cache)."""

import ctypes
import functools
import glob
import inspect
import os
import random
import uuid


def claimed() -> int:
    """Number of CPU cores this process may use."""
    env = os.environ.get("SP_THREADS")
    if env:
        return int(env)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


@functools.cache
def _thread_pool(n_workers: int):
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(max_workers=n_workers)


def map_threads(fn, items):
    """Map ``fn`` across ``items`` using at most ``claimed()`` persistent worker threads."""
    seq = list(items)
    n = claimed()
    if n <= 1 or len(seq) <= 1:
        return [fn(x) for x in seq]
    return list(_thread_pool(n).map(fn, seq))


def jax_gpu_visible() -> bool:
    """Whether a GPU may be visible to JAX, without starting XLA's client."""
    platforms = (os.environ.get("JAX_PLATFORMS") or "").strip().lower()
    if platforms:
        return any(p.strip() in ("gpu", "cuda") for p in platforms.split(","))
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda is not None:
        val = cuda.strip().lower()
        if not val or val == "nodevfiles" or val.startswith("-"):
            return False
    elif os.environ.get("SLURM_JOB_ID"):
        return False
    if not glob.glob("/dev/nvidia[0-9]*"):
        return False
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    return True


def configure_xla_gpu():
    """Disable slow XLA Triton GEMM autotuning on GPU unless the user configured it.

    Cuts cold GPU compilation time ~5-10x with identical steady-state runtime.
    """
    if not jax_gpu_visible():
        return
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_gpu_autotune_level" not in flags:
        os.environ["XLA_FLAGS"] = (flags + " --xla_gpu_autotune_level=0").strip()


def gpu_jit(fn=None, **jit_kwargs):
    """Wrap ``jax.jit`` with ``xla_gpu_autotune_level=0`` on GPU unless overridden.

    Applies per-compile XLA options directly so cold GPU compile stays fast even
    when the caller imported ``jax`` before ``tael``.
    """
    import jax

    opts = jit_kwargs.pop("compiler_options", None)
    if opts is None and jax_gpu_visible():
        if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", ""):
            if "compiler_options" in inspect.signature(jax.jit).parameters:
                opts = {"xla_gpu_autotune_level": 0}
    if opts is not None:
        jit_kwargs["compiler_options"] = opts
    if fn is not None:
        return jax.jit(fn, **jit_kwargs)
    return functools.partial(jax.jit, **jit_kwargs)


@functools.cache
def start_jax_on_cpu(width=None):
    """Start JAX's CPU client with thread pools sized for ``width`` cores."""
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    import jax

    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        cpu = jax.devices("cpu")[0]
        jax.jit(lambda x: x + 1)(jax.device_put(0.0, cpu)).block_until_ready()
        return

    cores = os.sched_getaffinity(0)
    few = random.Random().sample(sorted(cores), min(width or claimed(), len(cores)))
    os.sched_setaffinity(0, few)
    try:
        cpu = jax.devices("cpu")[0]
        jax.jit(lambda x: x + 1)(jax.device_put(0.0, cpu)).block_until_ready()
    finally:
        if os.path.isdir("/proc/self/task"):
            for thread in os.listdir("/proc/self/task"):
                try:
                    os.sched_setaffinity(int(thread), cores)
                except OSError:
                    pass


def use_jax_cache():
    """Keep compiled XLA programs in ``$SP_JAX_CACHE_DIR`` with atomic writes."""
    cache_dir = os.environ.get("SP_JAX_CACHE_DIR")
    if not cache_dir:
        return
    import jax

    jax.config.update("jax_compilation_cache_dir", cache_dir)
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    _write_cache_atomically()


def _write_cache_atomically():
    try:
        from jax._src.lru_cache import _CACHE_SUFFIX, LRUCache
    except ImportError:
        return
    if getattr(LRUCache.put, "_sp_atomic", False):
        return
    orig_put = LRUCache.put

    def _atomic_put(self, key: str, value: bytes) -> None:
        if self.eviction_enabled:
            return orig_put(self, key, value)
        if not key:
            raise ValueError("key cannot be empty")
        cache_path = self.path / f"{key}{_CACHE_SUFFIX}"
        if cache_path.exists():
            return
        tmp = self.path / (
            f".{key}.{os.getpid()}.{uuid.uuid4().hex}{_CACHE_SUFFIX}.tmp"
        )
        try:
            tmp.write_bytes(value)
            os.replace(tmp, cache_path)
        finally:
            tmp.unlink(missing_ok=True)

    _atomic_put._sp_atomic = True
    LRUCache.put = _atomic_put
