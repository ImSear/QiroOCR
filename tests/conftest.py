"""Shared pytest fixtures for headless Qt tests."""
from __future__ import annotations

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def app():
    from PySide6.QtWidgets import QApplication

    inst = QApplication.instance()
    if inst is None:
        inst = QApplication(sys.argv[:1])
    return inst
