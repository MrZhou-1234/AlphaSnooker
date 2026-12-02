"""Polite, cached public-source HTTP with explicit robots and failure records."""

from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
import urllib.error
import urllib.request
import urllib.robotparser
from pathlib import Path
from urllib.parse import urlsplit

from .store import utc_now

USER_AGENT = "SnookerEloLocal/1.0 (personal research; cached, low-rate)"
ALLOWED_HOSTS = {"www.snooker.org", "www.wst.tv", "players.snooker.web.gc.wstservices.co.uk",
                 "images.gc.wstservices.co.uk", "matches.snooker.web.gc.wstservices.co.uk",
                 "tournaments.snooker.web.gc.wstservices.co.uk"}


class CachedHTTP:
    def __init__(self, root, store, *, delay=1.2, timeout=35):
        self.root, self.store = Path(root), store
        self.root.mkdir(parents=True, exist_ok=True)
        self.delay, self.timeout = delay, timeout
        self._last, self._robots = {}, {}
        self._lock = threading.Lock()

    @staticmethod
    def _write_metadata(path, metadata):
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata), encoding="utf-8")
        temporary.replace(path)

    def _request(self, url, headers=None):
        host = urlsplit(url).netloc
        with self._lock:
            remaining = self.delay - (time.monotonic() - self._last.get(host, 0))
            if remaining > 0:
                time.sleep(remaining)
            self._last[host] = time.monotonic()
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                       **(headers or {})})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            if urlsplit(response.url).netloc not in ALLOWED_HOSTS:
                raise ValueError("Source redirected outside approved public hosts")
            content = response.read(15_000_001)
            if len(content) > 15_000_000:
                raise ValueError("Source response exceeds size limit")
            return content, dict(response.headers)

    def _check_robots(self, url):
        split = urlsplit(url)
        if split.netloc not in self._robots:
            robots_url = f"{split.scheme}://{split.netloc}/robots.txt"
            try:
                text = self._request(robots_url)[0].decode("utf-8", "replace")
                if "<html" in text.lower() or "user-agent:" not in text.lower():
                    raise ValueError("Host does not publish a usable robots.txt")
                parser = urllib.robotparser.RobotFileParser(robots_url)
                parser.parse(text.splitlines())
                self._robots[split.netloc] = parser
                self.store.source(robots_url, "ok")
            except urllib.error.HTTPError as error:
                if error.code == 429 or not 400 <= error.code < 500:
                    raise RuntimeError(f"Robots temporarily unreachable ({error.code}); deferred") from error
                # RFC 9309 §2.3.1.3: 4xx on /robots.txt means unavailable,
                # not an authorization challenge on a different public resource.
                # Endpoint 401/403/429 is still raised by get(), never bypassed.
                self._robots[split.netloc] = None
                self.store.source(robots_url, "unavailable", error=str(error))
            except OSError as error:
                self.store.source(robots_url, "unreachable", error=str(error))
                raise RuntimeError("Robots unreachable; source update deferred") from error
            except ValueError as error:
                # Not a captcha bypass: only publicly linked, low-rate endpoints
                # are used when a server returns its normal SPA for robots.txt.
                self._robots[split.netloc] = None
                self.store.source(robots_url, "unavailable", error=str(error))
        parser = self._robots[split.netloc]
        if parser and not parser.can_fetch(USER_AGENT, url):
            raise RuntimeError(f"robots.txt disallows {url}")

    def get(self, url, *, ttl=21600, force=False):
        split = urlsplit(url)
        if split.scheme != "https" or split.netloc not in ALLOWED_HOSTS:
            raise ValueError("Only approved public HTTPS source hosts are supported")
        key = hashlib.sha256(url.encode()).hexdigest()
        body_file, meta_file = self.root / f"{key}.body", self.root / f"{key}.json"
        try:
            metadata = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        except (OSError, ValueError):
            metadata = {}  # Interrupted cache metadata is recoverable by refetching.
        if body_file.exists() and not force and time.time() - metadata.get("time", 0) < ttl:
            return body_file.read_bytes()
        self._check_robots(url)
        headers = {}
        for name, field in (("If-None-Match", "ETag"), ("If-Modified-Since", "Last-Modified")):
            if metadata.get(field):
                headers[name] = metadata[field]
        try:
            for attempt in range(2):
                try:
                    raw, response_headers = self._request(url, headers)
                    break
                except (OSError, http.client.IncompleteRead) as error:
                    if isinstance(error, urllib.error.HTTPError) or attempt:
                        raise
                    time.sleep(2)
        except urllib.error.HTTPError as error:
            if error.code == 304 and body_file.exists():
                metadata.update(time=time.time(), checked=utc_now())
                self._write_metadata(meta_file, metadata)
                self.store.source(url, "not_modified", bytes=body_file.stat().st_size)
                return body_file.read_bytes()
            self.store.source(url, "error", error=str(error), cached=body_file.exists())
            raise
        except (OSError, http.client.IncompleteRead) as error:
            self.store.source(url, "error", error=str(error), cached=body_file.exists())
            raise
        temporary = body_file.with_suffix(".tmp")
        temporary.write_bytes(raw)
        temporary.replace(body_file)
        metadata = {"url": url, "time": time.time(), "checked": utc_now(),
                    "ETag": response_headers.get("ETag"),
                    "Last-Modified": response_headers.get("Last-Modified")}
        self._write_metadata(meta_file, metadata)
        self.store.source(url, "ok", bytes=len(raw))
        return raw

    def seed(self, url, raw):
        """Import already fetched original research bytes without refetching."""
        key = hashlib.sha256(url.encode()).hexdigest()
        (self.root / f"{key}.body").write_bytes(raw)
        self._write_metadata(self.root / f"{key}.json", {
            "url": url, "time": time.time(), "checked": utc_now()})
