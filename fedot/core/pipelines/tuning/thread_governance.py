"""Native thread-pool governance for FEDOT fits.

FEDOT exposes a single ``n_jobs`` knob that is used both as the number of
concurrent pipeline evaluations *and* as the per-model thread count.  Some fit
entry points (the initial-assumption fit and the post-hoc OOF archive ensemble)
never bounded the ambient OpenMP/BLAS/threadpoolctl pools, so the native
libraries can spawn far more OS threads than there are physical cores.  This
CPU oversubscription inflates the wall-clock of every trial and therefore
reduces the number of HPO trials / OOF members that fit inside a fixed budget.

This module centralises the thread budget computation so that every fit entry
point uses the same policy: a single fit may use
``max(1, n_jobs // n_concurrent_fits)`` native threads, clamped to the physical
core count.  ``n_jobs <= 0`` (FEDOT's ``-1`` "use all cores" convention) is
resolved to the physical core count instead of leaving the pools unbounded.
"""

import os
from contextlib import contextmanager

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional dependency
    threadpool_limits = None


def _physical_cpu_count() -> int:
    try:
        count = os.cpu_count()
    except (ValueError, OSError):
        count = None
    return max(1, int(count or 1))


def resolve_native_threads(n_jobs, n_concurrent_fits: int = 1) -> int:
    """Return the number of native library threads a single fit may use.

    Args:
        n_jobs: the FEDOT thread budget (``-1`` means "all cores").
        n_concurrent_fits: how many fits are executed concurrently.

    Returns:
        A strictly positive integer thread cap.
    """
    try:
        budget = int(n_jobs)
    except (TypeError, ValueError):
        budget = 0
    if budget <= 0:
        budget = _physical_cpu_count()
    budget = min(budget, _physical_cpu_count())
    try:
        concurrent = max(1, int(n_concurrent_fits))
    except (TypeError, ValueError):
        concurrent = 1
    return max(1, budget // concurrent)


@contextmanager
def native_thread_limits(n_jobs, n_concurrent_fits: int = 1, log=None):
    """Context manager bounding native thread pools for the enclosed fit(s).

    Yields the number of threads the runtime was capped to.  When
    ``threadpoolctl`` is unavailable the pools are left untouched but the
    situation is reported explicitly through ``log`` (never silently ignored).
    """
    native_threads = resolve_native_threads(n_jobs, n_concurrent_fits)
    if threadpool_limits is None:
        if log is not None:
            log.message('threadpoolctl is unavailable: native thread pools are left '
                        f'unbounded (requested cap was {native_threads}).')
        yield native_threads
        return
    with threadpool_limits(limits=native_threads):
        if log is not None:
            log.debug(f'Native thread pools capped to {native_threads} '
                      f'(n_jobs={n_jobs}, concurrent_fits={n_concurrent_fits}).')
        yield native_threads
