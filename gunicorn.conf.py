# gunicorn.conf.py
# Natural Hazards Insurance Advisor

import os
import multiprocessing

# Required for macOS + PyTorch/sentence-transformers compatibility
# fork() crashes with PyTorch on macOS — must use spawn
multiprocessing.set_start_method('spawn', force=True)

# Server socket
bind = f"0.0.0.0:{os.environ.get('GUNICORN_PORT', '5001')}"

# Workers — keep at 1 locally due to sentence-transformers model memory
# Each worker loads the full 438MB model independently
workers = 1
worker_class = "gthread"
threads = 4

# Timeouts — long because RAG + Claude streaming can take 30-60s
timeout = 120
keepalive = 5

# Logging
accesslog = "-"   # stdout
errorlog = "-"    # stderr
loglevel = "info"

# Reload on code changes (dev only — remove in prod)
reload = os.environ.get('FLASK_ENV') == 'development'