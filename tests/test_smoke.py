"""Smoke test: the package installs and imports."""

import sentinel


def test_package_imports():
    assert sentinel.__version__ == "0.1.0"
