"""Portable runtime helpers (CPU thread count, JAX GPU detection, atomic XLA cache)."""

import ctypes
import functools
import glob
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
