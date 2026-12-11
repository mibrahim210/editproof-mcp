"""Safe boundary input loading for path, HTTPS URL, and base64 payloads (Tech Stack §6).

URL rules:
- HTTPS only
- Allow only globally routable IP addresses (`ipaddress.is_global` after unwrapping
  IPv4-mapped, 6to4, and NAT64 addresses)
- Resolve DNS once, validate all returned IPs, then connect to the pinned literal IP
  while keeping the original hostname for TLS SNI and the HTTP Host header (no DNS rebinding)
- No redirects (prevents SSRF redirect bypass)
- Short timeout and strict byte size cap (`MAX_BODY_BYTES`)
- Local `path` inputs may be disabled on the HTTP transport (`allow_path=False`)
"""

from __future__ import annotations

import base64
import contextvars
import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import httpx
from pydantic import BaseModel, ConfigDict, model_validator

from editproof.config import MAX_BODY_BYTES
from editproof.core.types import EditProofError

URL_TIMEOUT_SECONDS: float = 10.0
_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")

# Context variable set to False by HTTP transport middleware; True by default (stdio / direct).
ALLOW_PATH_INPUTS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "editproof_allow_path_inputs", default=True
)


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


def _unwrap_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Unwrap IPv4-mapped, 6to4, and NAT64 IPv6 addresses to their embedded IPv4 address."""
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return addr.ipv4_mapped
        if addr.sixtofour is not None:
            return addr.sixtofour
        if addr in _NAT64_WELL_KNOWN_PREFIX:
            return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return addr


def _is_forbidden_ip(ip_str: str) -> bool:
    """Return True unless the address is strictly globally routable (`is_global`)."""
    try:
        addr = _unwrap_ip(ipaddress.ip_address(ip_str))
    except ValueError:
        return True
    return not bool(addr.is_global)


def _format_ip_netloc(ip_str: str, port: int | None) -> str:
    addr = ipaddress.ip_address(ip_str)
    host_part = f"[{ip_str}]" if isinstance(addr, ipaddress.IPv6Address) else ip_str
    return f"{host_part}:{port}" if port is not None else host_part


def validate_safe_https_url(url: str) -> str:
    """Validate an HTTPS URL, resolve DNS once, verify every IP is_global, and return a pinned-IP URL."""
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

    port = parsed.port or 443
    pinned_ip: str

    # Check if hostname is already an IP literal
    try:
        ipaddress.ip_address(lower_host)
    except ValueError:
        # Resolve DNS ONCE and check every returned address
        try:
            infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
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
                    f"Refusing to fetch URL resolving to non-global address ({ip_str}).",
                )
        pinned_ip = str(infos[0][4][0])
    else:
        if _is_forbidden_ip(lower_host):
            raise EditProofError(
                "INVALID_INPUT",
                f"Refusing to fetch non-global IP address: {hostname!r}.",
            )
        pinned_ip = lower_host

    pinned_netloc = _format_ip_netloc(pinned_ip, parsed.port)
    return urlunparse(
        (parsed.scheme, pinned_netloc, parsed.path, parsed.params, parsed.query, "")
    )


def load_bytes_from_url(
    url: str,
    *,
    max_bytes: int = MAX_BODY_BYTES,
    timeout: float = URL_TIMEOUT_SECONDS,
) -> bytes:
    """Fetch bytes from a validated public HTTPS URL pinned to its resolved IP (no re-resolve)."""
    orig_parsed = urlparse(url)
    orig_host = orig_parsed.hostname or ""
    host_header = orig_host if orig_parsed.port in (None, 443) else f"{orig_host}:{orig_parsed.port}"

    pinned_url = validate_safe_https_url(url)
    try:
        with httpx.stream(
            "GET",
            pinned_url,
            headers={"Host": host_header} if host_header else None,
            extensions={"sni_hostname": orig_host} if orig_host else None,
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
    allow_path: bool | None = None,
) -> bytes:
    """Load raw bytes from a validated ImageSource (path, HTTPS URL, or base64)."""
    if source.base64 is not None:
        raw_b64 = source.base64.strip()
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
    effective_allow_path = ALLOW_PATH_INPUTS.get() if allow_path is None else allow_path
    if not effective_allow_path:
        raise EditProofError(
            "INVALID_INPUT",
            "Local 'path' image inputs are disabled on the HTTP transport; supply an HTTPS 'url' or 'base64' payload.",
        )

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
