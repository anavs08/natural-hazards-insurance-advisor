# wsgi.py — Gunicorn entrypoint
# Usage: gunicorn -c gunicorn.conf.py wsgi:app

# Must be set FIRST before any PyTorch/sentence-transformers imports
# Prevents macOS fork() crash with PyTorch MPS
import multiprocessing
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass

import sys
import os

# Ensure api/ is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'api'))

from api.tool_gateway import app