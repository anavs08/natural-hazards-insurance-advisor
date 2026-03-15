# run.py — Local development server
# Avoids Gunicorn fork() crash with PyTorch/sentence-transformers on macOS
# For production (GCP/Linux), use: gunicorn -c gunicorn.conf.py wsgi:app

import sys
import os

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'api'))

from tool_gateway import app

if __name__ == '__main__':
    port = int(os.environ.get('GUNICORN_PORT', 5001))
    print(f"Starting development server on http://localhost:{port}")
    print("For production, use: gunicorn -c gunicorn.conf.py wsgi:app")
    app.run(host='0.0.0.0', port=port, threaded=True, debug=False)