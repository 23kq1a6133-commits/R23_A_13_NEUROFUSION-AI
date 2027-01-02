"""Standalone API (database only, no live camera): python -m neurofusion.backend"""
import os

import uvicorn

from .app import create_app
from .context import CTX

CTX.open_store(os.environ.get("NF_FUS_DB_PATH", ""))
uvicorn.run(create_app(), host=os.environ.get("NF_API_HOST", "127.0.0.1"), port=int(os.environ.get("NF_API_PORT", "8000")))
