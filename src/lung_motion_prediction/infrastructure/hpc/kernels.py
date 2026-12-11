"""Optional Numba kernels. They are benchmark candidates, used by the pipeline only if
``scripts/benchmark.py`` shows a gain over the vectorised NumPy equivalents on the target machine."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray


def numba_displacement_magnitude() -> Callable[
    [NDArray[np.floating], NDArray[np.floating]], NDArray[np.float64]
]:
    """Build a fused, parallel ``|positions - reference|`` kernel; needs the ``hpc`` extra."""
    import numba

    @numba.njit(parallel=True, cache=False)
    def kernel(positions: Any, reference: Any) -> Any:
        t, n, _ = positions.shape
        out = np.empty((t, n), dtype=np.float64)
        for i in numba.prange(t):
            for j in range(n):
                dx = positions[i, j, 0] - reference[j, 0]
                dy = positions[i, j, 1] - reference[j, 1]
                dz = positions[i, j, 2] - reference[j, 2]
                out[i, j] = np.sqrt(dx * dx + dy * dy + dz * dz)
        return out

    return kernel
