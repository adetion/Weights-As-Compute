import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


@pytest.fixture(scope="session")
def kernel_lib():
    """Build the C library on demand; skip kernel tests if no compiler."""
    from sdq import kernels

    lib = kernels.get_lib()
    if lib is None:
        try:
            kernels.build()
        except Exception as exc:  # noqa: BLE001 - no compiler is a skip, not a failure
            pytest.skip("cannot build C kernel: %s" % exc)
        kernels.reset_cache()
        lib = kernels.get_lib()
    if lib is None:
        pytest.skip("C kernel library unavailable")
    return lib
