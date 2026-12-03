"""Required official-live lane: exact production source GETs, never OpenAI.

The core zero-egress profile is unchanged. This subclass adds a bounded,
thread-local permission only while the genuine official reader performs one
exact GET. DNS addresses, TLS hostname verification and actual response bytes
are observed without replacing the reader, its parser or its response data.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import socket
import ssl
import sys
import threading
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from e2e1_provider_isolation import ProviderIsolation, ProviderIsolationError, _loopback, deterministic_environment

ROOT = Path(__file__).resolve().parents[1]
URLS = (
    "https://www.parks.ca.gov/?page_id=570",
    "https://roads.dot.ca.gov/roadscell.php?roadnumber=1",
    "https://hearstcastle.org/plan/faqs/",
    "https://www.nps.gov/yose/planyourvisit/lowerfalltrail.htm",
    "https://www.nps.gov/yose/planyourvisit/cooksmeadowtrail.htm",
    "https://www.nps.gov/yose/planyourvisit/glacierpoint.htm",
    "https://www.nps.gov/places/000/sentinel-dome-and-taft-point-trailhead.htm",
    "https://www.nps.gov/yose/planyourvisit/mg.htm",
    "https://www.nps.gov/yose/learn/historyculture/historycenter.htm",
    "https://www.nps.gov/yose/planyourvisit/conditions.htm",
)
MAX_OFFICIAL_GETS = 2 * (3 + 3 + 7)


def now():
    return datetime.now(UTC).isoformat()


class OfficialSourceIsolation(ProviderIsolation):
    def __init__(self, output, run_id):
        super().__init__(output, run_id)
        self.local = threading.local()
        self.reader_code = None
        self.compiler_code = None
        self.record.update(
            schema_version="e2e1-official-source-isolation-v1",
            profile="required_official_live_replan",
            zero_egress_claimed=False,
            official_get_cap=MAX_OFFICIAL_GETS,
            official_requests=[],
            official_reads=[],
        )
        self.record["guard_boundaries"] = [
            *self.record["guard_boundaries"],
            "urllib.request.OpenerDirector.open",
            "socket.getaddrinfo",
            "ssl.SSLContext.wrap_socket",
        ]

    def _binding(self, *, require_reader=True):
        reader, compiler = None, None
        frame = inspect.currentframe()
        try:
            while frame:
                if frame.f_code is self.reader_code:
                    reader = frame
                if frame.f_code is self.compiler_code:
                    compiler = frame
                frame = frame.f_back
            if (require_reader and reader is None) or compiler is None:
                self._deny("official_source_callstack")
            operations = compiler.f_locals["operations"]
            parent = compiler.f_locals["compiler"].parent_plan
            if (
                len(operations) != 1
                or operations[0]["type"] != "replan_trip"
                or operations[0]["target"] != "trip"
                or operations[0]["source"] != "copilot"
            ):
                self._deny("official_source_operation")
            result = {
                "request_id": "trip_request_" + compiler.f_locals["identity"],
                "operation": operations[0],
                "parent_plan_id": parent["plan_id"],
                "parent_content_hash": parent["content_hash"],
            }
            if reader is not None:
                result.update(source_id=reader.f_locals["name"], reader_url=reader.f_locals["url"])
            return result
        finally:
            del frame, reader, compiler

    def _audit_socket(self, event, arguments):
        if not self.active or event != "socket.connect":
            return
        connection, address = arguments
        if connection.family not in (socket.AF_INET, socket.AF_INET6):
            return
        if isinstance(address, tuple) and _loopback(address[0]):
            return super()._audit_socket(event, arguments)
        active = getattr(self.local, "request", None)
        if (
            active is None
            or not isinstance(address, tuple)
            or address[1] != 443
            or address[0] not in active["resolved_addresses"]
            or self._binding()["request_id"] != active["request_id"]
        ):
            self._deny("socket.connect")
        active["connections"].append({"address": address[0], "port": address[1], "at": now()})

    def __enter__(self):
        super().__enter__()
        try:
            from itinerary_system.product_app import trip_replanner
            from itinerary_system.product_app.official_travel import OFFICIAL_URLS, read_official_sources
            from itinerary_system.product_app.trip_replanner import compile_trip_replan
            from itinerary_system.product_app.yosemite_extension import YOSEMITE_URLS

            if (
                tuple(OFFICIAL_URLS[key] for key in ("big_sur_park", "highway_1", "hearst_castle"))
                + tuple(YOSEMITE_URLS.values())
                != URLS
            ):
                raise ProviderIsolationError("official_source_allowlist_drift")
            self.reader_code = read_official_sources.__code__
            self.compiler_code = compile_trip_replan.__code__
            original_open = urllib.request.OpenerDirector.open
            original_dns = socket.getaddrinfo
            original_tls = ssl.SSLContext.wrap_socket
            original_process = urllib.request.HTTPErrorProcessor.http_response

            def observed_reader(**flags):
                # Observation only: the original reader/parser executes, and its
                # exact returned object is passed through without substitution.
                result = read_official_sources(**flags)
                binding = self._binding(require_reader=False)
                self.record["official_reads"].append(
                    {**binding, "flags": flags, "records": json.loads(json.dumps(result)), "returned_at": now()}
                )
                self._write()
                return result

            def retain_body(row, raw):
                name = f"official_{row['sequence']:03d}.body"
                (self.output.parent / name).write_bytes(raw)
                row.update(
                    body_file=name, body_bytes=len(raw), body_sha256=hashlib.sha256(raw).hexdigest(), completed_at=now()
                )
                self._write()

            def processed(processor, request, response):
                active = getattr(self.local, "request", None)
                if active is not None:
                    active.update(status=response.status, response_url=response.geturl())
                    if response.status != 200:
                        retain_body(active, response.read(1_000_001))
                return original_process(processor, request, response)

            def resolve(host, port, *args, **kwargs):
                active = getattr(self.local, "request", None)
                if active is not None:
                    if host != urlsplit(active["url"]).hostname or port != 443:
                        self._deny("official_source_dns")
                    self._binding()
                elif not _loopback(host):
                    self._deny("nonlocal_dns")
                result = original_dns(host, port, *args, **kwargs)
                if active is not None:
                    addresses = sorted({item[4][0] for item in result})
                    if not addresses or any(_loopback(value) for value in addresses):
                        self._deny("official_source_dns_address")
                    active["resolved_addresses"] = addresses
                return result

            def wrap(context, sock, *args, **kwargs):
                active = getattr(self.local, "request", None)
                if active is not None:
                    if (
                        not context.check_hostname
                        or context.verify_mode != ssl.CERT_REQUIRED
                        or kwargs.get("server_hostname") != urlsplit(active["url"]).hostname
                    ):
                        self._deny("official_source_tls")
                    self._binding()
                result = original_tls(context, sock, *args, **kwargs)
                if active is not None:
                    active["tls"] = {
                        "server_hostname": kwargs["server_hostname"],
                        "check_hostname": context.check_hostname,
                        "verify_mode": int(context.verify_mode),
                        "version": result.version(),
                    }
                return result

            def opened(opener, request, data=None, timeout=socket._GLOBAL_DEFAULT_TIMEOUT):
                url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
                if _loopback(urlsplit(url).hostname):
                    return original_open(opener, request, data, timeout)
                binding = self._binding()
                extension = binding["operation"]["parameters"].get("additional_yosemite_days") == 3
                if (
                    url not in URLS
                    or binding["reader_url"] != url
                    or not isinstance(request, urllib.request.Request)
                    or request.get_method() != "GET"
                    or data is not None
                    or request.data is not None
                    or timeout != 8
                    or request.has_proxy()
                    or any(
                        isinstance(handler, urllib.request.ProxyHandler) and handler.proxies
                        for handler in opener.handlers
                    )
                    or getattr(self.local, "request", None) is not None
                    or url in URLS[3:]
                    and not extension
                ):
                    self._deny("official_source_request")
                with self._lock:
                    if len(self.record["official_requests"]) >= MAX_OFFICIAL_GETS:
                        self._deny("official_source_request_cap")
                    prior = self.record["official_requests"]
                    if sum(row["url"] == url for row in prior) >= (4 if url in URLS[:3] else 2) or any(
                        row["url"] == url and row["request_id"] == binding["request_id"] for row in prior
                    ):
                        self._deny("official_source_per_URL_or_operation_cap")
                    row = {
                        **binding,
                        "sequence": len(self.record["official_requests"]) + 1,
                        "url": url,
                        "method": "GET",
                        "timeout_seconds": timeout,
                        "started_at": now(),
                        "resolved_addresses": [],
                        "connections": [],
                        "tls": None,
                        "status": None,
                        "body_file": None,
                        "error_type": None,
                        "completed_at": None,
                    }
                    self.record["official_requests"].append(row)
                    self._write()
                self.local.request = row
                try:
                    response = original_open(opener, request, data, timeout)
                    row["status"] = response.status
                    row["response_url"] = response.geturl()
                    original_read = response.read

                    def read(amount=-1):
                        if amount != 1_000_001 or row["body_file"] is not None:
                            self._deny("official_source_read_bound")
                        raw = original_read(amount)
                        retain_body(row, raw)
                        return raw

                    response.read = read
                    return response
                except BaseException as error:
                    row.update(error_type=type(error).__name__, completed_at=now())
                    self._write()
                    raise
                finally:
                    self.local.request = None

            from unittest.mock import patch

            # getproxies has an OS-registry fallback on Windows. Disable discovery
            # only in this disposable profile; reject a nonempty ProxyHandler too.
            self._patches.enter_context(patch.object(urllib.request, "getproxies", lambda: {}))
            self._patches.enter_context(patch.object(trip_replanner, "read_official_sources", observed_reader))
            self._patches.enter_context(patch.object(urllib.request.OpenerDirector, "open", opened))
            self._patches.enter_context(patch.object(urllib.request.HTTPErrorProcessor, "http_response", processed))
            self._patches.enter_context(patch.object(urllib.request.HTTPErrorProcessor, "https_response", processed))
            self._patches.enter_context(patch.object(socket, "getaddrinfo", resolve))
            self._patches.enter_context(patch.object(ssl.SSLContext, "wrap_socket", wrap))
            return self
        except BaseException:
            super().__exit__(*sys.exc_info())
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    os.environ.update(deterministic_environment(os.environ))
    for key in tuple(os.environ):
        if key.lower().endswith("_proxy"):
            del os.environ[key]
    for path in (ROOT / "src", ROOT / "scripts"):
        sys.path.insert(0, str(path))
    try:
        with OfficialSourceIsolation(args.output, args.run_id) as guard:
            import uvicorn

            from itinerary_system.product_app.api import create_product_app

            app = create_product_app(state_root=args.state_root, application_port=args.port)
            guard.check_adapter(app.state.product_runtime)
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="info"))
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            try:
                if sys.stdin.readline().strip() != "stop":
                    raise ProviderIsolationError("e2e1_shutdown_command_missing")
            finally:
                guard.record["server_started"] = server.started
                server.should_exit = True
                thread.join(timeout=15)
                guard.record["server_stopped"] = not thread.is_alive()
            if thread.is_alive() or not server.started:
                raise ProviderIsolationError("e2e1_server_lifecycle_incomplete")
        return 0
    except Exception:
        print("e2e1_official_source_server_failed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
