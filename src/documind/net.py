"""Shared HTTP helpers."""

from __future__ import annotations

import os
import ssl

import certifi


def ssl_context() -> ssl.SSLContext:
    """TLS context backed by certifi's CA bundle.

    Used explicitly so a stale ``SSL_CERT_FILE`` environment variable cannot
    break HTTPS requests.
    """
    return ssl.create_default_context(cafile=certifi.where())


def repair_ssl_env() -> None:
    """Point ``SSL_CERT_FILE`` at certifi if it names a file that does not exist.

    A stale value breaks every HTTPS client, including the embedding model
    download, which would silently fall back to the hashing embedder.
    """
    path = os.environ.get("SSL_CERT_FILE")
    if path and not os.path.isfile(path):
        os.environ["SSL_CERT_FILE"] = certifi.where()
