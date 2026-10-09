"""Root conftest: ensure the project root is on sys.path for all tests."""
import sys
import os

# Add project root so that `core`, `experiments`, and `src` are importable.
sys.path.insert(0, os.path.dirname(__file__))
