"""Shared HTTP helpers."""

from __future__ import annotations

import ssl

import certifi


def ssl_context() -> ssl.SSLContext:
    """TLS context backed by certifi's CA bundle.

    Used explicitly so a stale ``SSL_CERT_FILE`` environment variable cannot
    break HTTPS requests.
    """
    return ssl.create_default_context(cafile=certifi.where())
