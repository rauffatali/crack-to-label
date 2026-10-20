"""Admission for the trusted, same-computer HTTP and browser WebSocket boundary."""

import re

from starlette.middleware.cors import CORSMiddleware
from starlette.responses import PlainTextResponse


_AUTHORITY = re.compile(rb"(?:127\.0\.0\.1|\[::1\]|localhost)(?::([1-9][0-9]{0,4}))?")


def _local_authority(value):
    match = _AUTHORITY.fullmatch(value)
    return match is not None and (match[1] is None or int(match[1]) <= 65535)


def _local_origin(value):
    scheme, separator, authority = value.partition(b"://")
    return separator == b"://" and scheme in (b"http", b"https") and _local_authority(authority)


class _LocalCORS(CORSMiddleware):
    def is_allowed_origin(self, origin):
        try:
            return _local_origin(origin.encode("ascii"))
        except UnicodeEncodeError:
            return False


class LocalAdmission:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = scope.get("headers", ())
        hosts = [value for name, value in headers if name.lower() == b"host"]
        origins = [value for name, value in headers if name.lower() == b"origin"]
        sites = [value for name, value in headers if name.lower() == b"sec-fetch-site"]
        host_ok = len(hosts) == 1 and _local_authority(hosts[0])
        origin_ok = (len(origins) == 1 and _local_origin(origins[0])) or (
            not origins and scope["type"] == "http"
        )
        site_ok = not sites or (len(sites) == 1 and sites[0].strip().lower() in (
            b"same-origin", b"same-site", b"none"
        ))
        if not (host_ok and origin_ok and site_ok):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008, "reason": "Local request required."})
            else:
                status = 400 if not host_ok else 403
                response = PlainTextResponse("Local request required.", status_code=status,
                                             headers={"Vary": "Origin, Sec-Fetch-Site"})
                await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def install_local_security(app):
    app.add_middleware(_LocalCORS, allow_credentials=True, allow_methods=["*"],
                       allow_headers=["*"], expose_headers=["X-Crack-To-Label-Project-Scope"])
    # Starlette prepends middleware: admission must wrap CORS and the router.
    app.add_middleware(LocalAdmission)
