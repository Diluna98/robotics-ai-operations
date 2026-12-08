"""ASGI application for Uvicorn."""
from .api import create_app

app = create_app()
