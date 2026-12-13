"""Smoke test: checks that the package can be imported.

Real tests get added next to each module as we write it.
"""

import pdm


def test_package_imports():
    assert pdm.__version__
