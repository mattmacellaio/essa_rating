"""Polite HTTP fetching with per-host throttling and block detection.

Sites that refuse automated clients (HTTP 401/403/429, Cloudflare "Just a
moment..." challenges, etc.) are reported as ``blocked``. The scraper does not
try to get around those protections; blocked studies are routed to other
open-access sources or to the manual-download queue instead.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import requests

USER_AGENT = "ESSA-Rating-Research-Pipeline/0.2 (academic research; python-requests)"
DEFAULT_DELAY = 1.5  # seconds between requests to the same host
MAX_BYTES = 80 * 1024 * 1024  # refuse to download anything larger than 80 MB
TIMEOUT = 45

_CHALLENGE_MARKERS = re.compile(
    rb"just a moment\.\.\.|cf-chl-|challenge-platform|attention required! \| cloudflare|"
    rb"captcha|access denied|are you a robot|enable javascript and cookies",
    re.IGNORECASE,
)


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: Optional[int]
    content_type: str
    content: bytes
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.status is not None and 200 <= self.status < 300

    @property
    def is_pdf(self) -> bool:
        return self.content[:5] == b"%PDF-"

    @property
    def is_html(self) -> bool:
        if self.is_pdf:
            return False
        head = self.content[:2048].lstrip().lower()
        return "html" in self.content_type or head.startswith((b"<!doctype html", b"<html"))

    @property
    def blocked(self) -> bool:
        if self.status in (401, 403, 429, 451):
            return True
        if self.status == 503 and _CHALLENGE_MARKERS.search(self.content[:20000]):
            return True
        # Interstitial challenge served with a 200
        return bool(
            self.is_html
            and len(self.content) < 30000
            and _CHALLENGE_MARKERS.search(self.content[:20000])
        )

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def kind(self) -> str:
        if self.error:
            return "error"
        if self.blocked:
            return "blocked"
        if not self.ok:
            return f"http_{self.status}"
        if self.is_pdf:
            return "pdf"
        if self.is_html:
            return "html"
        return "other"


class Fetcher:
    """requests.Session wrapper: identifies itself, throttles per host, caps size."""

    def __init__(self, delay: float = DEFAULT_DELAY):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
            }
        )
        self._last_hit: dict[str, float] = {}
        self._cache: dict[str, FetchResult] = {}

    def _throttle(self, url: str) -> None:
        host = urlparse(url).netloc.lower()
        wait = self._last_hit.get(host, 0) + self.delay - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_hit[host] = time.monotonic()

    def get(self, url: str, *, params: Optional[dict] = None,
            use_cache: bool = True) -> FetchResult:
        key = url if not params else f"{url}?{sorted(params.items())}"
        if use_cache and key in self._cache:
            return self._cache[key]
        self._throttle(url)
        try:
            resp = self.session.get(url, params=params, timeout=TIMEOUT, stream=True,
                                    allow_redirects=True)
            chunks, total = [], 0
            for chunk in resp.iter_content(chunk_size=65536):
                total += len(chunk)
                if total > MAX_BYTES:
                    resp.close()
                    result = FetchResult(url, resp.url, resp.status_code,
                                         resp.headers.get("Content-Type", ""), b"",
                                         error=f"response larger than {MAX_BYTES} bytes")
                    break
                chunks.append(chunk)
            else:
                result = FetchResult(url, resp.url, resp.status_code,
                                     resp.headers.get("Content-Type", "").lower(),
                                     b"".join(chunks))
        except requests.RequestException as exc:
            result = FetchResult(url, url, None, "", b"", error=f"{type(exc).__name__}: {exc}")
        if use_cache:
            self._cache[key] = result
        return result

    def clear_cache(self, keep_html: bool = True) -> None:
        """Drop cached bodies (PDFs can be large); WWC search pages stay cached."""
        self._cache = {k: v for k, v in self._cache.items()
                       if keep_html and "/WWC/Search/" in k}

    def get_json(self, url: str, params: Optional[dict] = None) -> Optional[dict]:
        res = self.get(url, params=params)
        if not res.ok:
            return None
        try:
            import json

            return json.loads(res.content)
        except ValueError:
            return None
