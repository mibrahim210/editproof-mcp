"""Safe boundary input loading for path, HTTPS URL, and base64 payloads (Tech Stack §6).

URL rules:
- HTTPS only
- No private, loopback, link-local, multicast, reserved, or unspecified IP addresses
- No redirects (prevents SSRF redirect bypass)
- Short timeout and strict byte size cap (`MAX_BODY_BYTES`)
"""

from __future__ import annotations

import base64
import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, model_validator

from editproof.config import MAX_BODY_BYTES
from editproof.core.types import EditProofError

URL_TIMEOUT_SECONDS: float = 10.0


class ImageSource(BaseModel):
    """Boundary input locator: exactly one of path, url, or base64 (Proposal Appendix B)."""

    model_config = ConfigDict(frozen=True)

    path: str | None = None
    url: str | None = None
    base64: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> ImageSource:
        provided = sum(1 for v in (self.path, self.url, self.base64) if v is not None)
        if provided != 1:
            raise ValueError("ImageSource must specify exactly one of 'path', 'url', or 'base64'.")
        return self


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_safe_https_url(url: str) -> str:
    """Validate that a URL is HTTPS and resolves only to public IP addresses."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise EditProofError(
            "INVALID_INPUT",
            f"Only HTTPS URLs are permitted (got scheme={parsed.scheme!r}).",
        )
    hostname = parsed.hostname
    if not hostname:
        raise EditProofError("INVALID_INPUT", "URL is missing a hostname.")

    lower_host = hostname.lower().rstrip(".")
    if lower_host in ("localhost", "localhost.localdomain") or lower_host.endswith(
        (".local", ".internal", ".localhost")
    ):
        raise EditProofError(
            "INVALID_INPUT",
            f"Refusing to fetch private/internal hostname: {hostname!r}.",
        )

    # Check if hostname is an IP literal first
    try:
        ipaddress.ip_address(lower_host)
    except ValueError:
        # Resolve DNS and check every returned address
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise EditProofError(
                "INVALID_INPUT", f"Unable to resolve URL hostname {hostname!r}: {exc}"
            ) from exc
        if not infos:
            raise EditProofError("INVALID_INPUT", f"Hostname {hostname!r} resolved to no addresses.")
        for info in infos:
            ip_str = str(info[4][0])
            if _is_forbidden_ip(ip_str):
                raise EditProofError(
                    "INVALID_INPUT",
                    f"Refusing to fetch URL resolving to private/internal address ({ip_str}).",
                )
    else:
        if _is_forbidden_ip(lower_host):
            raise EditProofError(
                "INVALID_INPUT",
                f"Refusing to fetch private/internal IP address: {hostname!r}.",
            )

    return url


def load_bytes_from_url(
    url: str,
    *,
    max_bytes: int = MAX_BODY_BYTES,
    timeout: float = URL_TIMEOUT_SECONDS,
) -> bytes:
    """Fetch bytes from a validated public HTTPS URL with strict size cap and timeout."""
    safe_url = validate_safe_https_url(url)
    try:
        with httpx.stream(
            "GET",
            safe_url,
            timeout=timeout,
            follow_redirects=False,
        ) as resp:
            if 300 <= resp.status_code < 400:
                raise EditProofError(
                    "INVALID_INPUT",
                    "URL redirects are not followed for security reasons; provide the direct HTTPS image URL.",
                )
            resp.raise_for_status()
            content_length = resp.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > max_bytes:
                        raise EditProofError(
                            "INVALID_INPUT",
                            f"Remote payload size {content_length} exceeds limit of {max_bytes} bytes.",
                        )
                except ValueError:
                    pass

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_bytes(chunk_size=65536):
                total += len(chunk)
                if total > max_bytes:
                    raise EditProofError(
                        "INVALID_INPUT",
                        f"Remote payload exceeded limit of {max_bytes} bytes during download.",
                    )
                chunks.append(chunk)
            return b"".join(chunks)
    except EditProofError:
        raise
    except Exception as exc:
        raise EditProofError("INVALID_INPUT", f"Failed to fetch URL: {exc}") from exc


def load_bytes_from_source(
    source: ImageSource,
    *,
    max_bytes: int = MAX_BODY_BYTES,
) -> bytes:
    """Load raw bytes from a validated ImageSource (path, HTTPS URL, or base64)."""
    if source.base64 is not None:
        raw_b64 = source.base64.strip()
        # Allow optional data URL prefix? No, strict base64 or strip data:image/...;base64,
        if raw_b64.startswith("data:") and ";base64," in raw_b64:
            raw_b64 = raw_b64.split(";base64,", 1)[1]
        if len(raw_b64) > (max_bytes * 4) // 3 + 16:
            raise EditProofError(
                "INVALID_INPUT",
                f"Base64 payload exceeds maximum allowed size ({max_bytes} bytes decoded).",
            )
        try:
            data = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise EditProofError("INVALID_INPUT", f"Invalid base64 payload: {exc}") from exc
        if len(data) > max_bytes:
            raise EditProofError(
                "INVALID_INPUT",
                f"Decoded payload ({len(data)} bytes) exceeds limit of {max_bytes} bytes.",
            )
        return data

    if source.url is not None:
        return load_bytes_from_url(source.url, max_bytes=max_bytes)

    assert source.path is not None
    p = Path(source.path)
    if not p.is_file():
        raise EditProofError("INVALID_INPUT", f"File not found: {source.path!r}.")
    size = p.stat().st_size
    if size > max_bytes:
        raise EditProofError(
            "INVALID_INPUT",
            f"File size ({size} bytes) exceeds limit of {max_bytes} bytes.",
        )
    return p.read_bytes()
