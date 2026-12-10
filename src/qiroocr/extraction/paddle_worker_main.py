"""Entry point for the PaddleOCR worker process.

Run with ``python -m qiroocr.extraction.paddle_worker_main --worker <mode>``.
This small Python module lets paddle_runner be distributed compiled.
"""
import sys

from qiroocr.extraction.paddle_runner import _worker

if __name__ == "__main__" and "--worker" in sys.argv:
    _worker(sys.argv[-1])
