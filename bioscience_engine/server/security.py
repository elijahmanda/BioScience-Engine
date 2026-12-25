"""Keep other websites, and other people on this computer, out of the local server.

The app can read files and run analyses, so a request must carry the random token
that only the address printed at start-up holds. It is swapped for a cookie on the
first visit. The Host check defeats DNS rebinding and the Origin check defeats
requests forged by other pages.
"""

from __future__ import annotations

import hmac
from http.cookies import CookieError, SimpleCookie
from urllib.parse import parse_qs, urlsplit

from starlette.responses import PlainTextResponse, RedirectResponse
from starlette.types import ASGIApp, Receive, Scope, Send

LOCAL = {"127.0.0.1", "localhost", "[::1]"}
HEADERS = [
    (b"content-security-policy",
     b"default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
     b"frame-ancestors 'none'; base-uri 'none'; form-action 'none'"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
]  # fmt: skip


def _host(value: str) -> str:
    return value.rsplit(":", 1)[0] if not value.endswith("]") else value


class Guard:
    def __init__(self, app: ASGIApp, token: str, hosts: set[str] | None):
        self.app, self.token, self.hosts = app, token, hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        response = self._check(scope)
        if response is not None:
            await response(scope, receive, send)
            return

        async def with_headers(message):
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), *HEADERS]
            await send(message)

        await self.app(scope, receive, with_headers)

    def _check(self, scope: Scope):
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get("host", "")
        if self.hosts is not None and _host(host) not in self.hosts:
            return PlainTextResponse("This address is not allowed.", 403)
        origin = headers.get("origin")
        if origin and urlsplit(origin).netloc != host:
            return PlainTextResponse("Requests from other sites are not allowed.", 403)

        cookie_name = f"bio_{scope['server'][1]}" if scope.get("server") else "bio"
        try:
            cookies = SimpleCookie(headers.get("cookie", ""))
        except CookieError:
            cookies = SimpleCookie()
        given = cookies[cookie_name].value if cookie_name in cookies else ""
        bearer = headers.get("authorization", "").removeprefix("Bearer ")
        if self._same(given) or self._same(bearer):
            return None
        asked = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("token", [""])[0]
        if scope["method"] == "GET" and scope["path"] == "/" and self._same(asked):
            response = RedirectResponse("/", 303)
            response.set_cookie(cookie_name, self.token, httponly=True, samesite="strict")
            return response
        return PlainTextResponse(
            "Open the app with the full address that `bio app` printed in the terminal; "
            "it holds the access token.", 401,
        )  # fmt: skip

    def _same(self, value: str) -> bool:
        return hmac.compare_digest(value.encode(), self.token.encode())
