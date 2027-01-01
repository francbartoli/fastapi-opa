"""The OPA decision request is awaited, through a client the caller may inject."""

import asyncio
import threading
from collections.abc import Awaitable
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from unittest.mock import AsyncMock
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.types import Receive
from starlette.types import Scope
from starlette.types import Send

from fastapi_opa import OPAConfig
from fastapi_opa import OPAMiddleware
from fastapi_opa.opa.opa_client import OPAClient
from tests.utils import AuthenticationDummy
from tests.utils import FakeOPAClient

SCOPE = {
    "type": "http",
    "method": "GET",
    "path": "/api/resource",
    "headers": [],
    "query_string": b"",
    "state": {},
}


class _AllowingOPA(BaseHTTPRequestHandler):
    # Keep-alive, as OPA does: the pooled connection outlives the request.
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        body = b'{"result": {"allow": true}}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def opa_server() -> Iterator[str]:
    """A local OPA that allows everything, reached over real sockets."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AllowingOPA)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.asyncio
async def test_the_decision_is_awaited_from_the_configured_client() -> None:
    """An injected client receives the OPA input and is awaited on the loop."""
    loops: list[asyncio.AbstractEventLoop] = []

    class RecordingClient(FakeOPAClient):
        async def post(self, url: str, *, json: object) -> Mock:
            loops.append(asyncio.get_running_loop())
            return await super().post(url, json=json)

    client = RecordingClient()
    config = OPAConfig(
        authentication=AuthenticationDummy(),
        opa_host="http://localhost:8181",
        opa_client=client,
    )
    app = AsyncMock()
    middleware = OPAMiddleware(app=app, config=config)

    await middleware(dict(SCOPE), AsyncMock(), AsyncMock())

    assert loops == [asyncio.get_running_loop()]
    url, body = client.calls[0]
    assert url == "http://localhost:8181/v1/data/httpapi/authz"
    assert body == {
        "input": {
            "stuff": "some info",
            "username": "John Doe",
            "role": "Administrator",
            "request_method": "GET",
            "request_path": ["api", "resource"],
        }
    }
    app.assert_called_once()


@pytest.mark.asyncio
async def test_the_default_client_is_httpx_with_a_five_second_timeout() -> (
    None
):
    config = OPAConfig(
        authentication=AuthenticationDummy(), opa_host="http://localhost:8181"
    )
    middleware = OPAMiddleware(app=AsyncMock(), config=config)

    client = middleware.opa_client
    assert isinstance(client, httpx.AsyncClient)
    assert client.timeout == httpx.Timeout(5.0)
    assert middleware.opa_client is client  # created once, then reused

    await middleware.aclose()
    assert client.is_closed


@pytest.mark.asyncio
async def test_waiting_for_opa_does_not_block_other_requests() -> None:
    """A second request reaches OPA while the first one still waits for it."""
    second_arrived = asyncio.Event()

    class SlowOPA(FakeOPAClient):
        async def post(self, url: str, *, json: object) -> Mock:
            if self.calls:
                second_arrived.set()
            else:
                self.calls.append((url, json))
                await second_arrived.wait()
            return await super().post(url, json=json)

    config = OPAConfig(
        authentication=AuthenticationDummy(),
        opa_host="http://localhost:8181",
        opa_client=SlowOPA(),
    )
    middleware = OPAMiddleware(app=AsyncMock(), config=config)

    def run() -> Awaitable[None]:
        return middleware(dict(SCOPE), AsyncMock(), AsyncMock())

    await asyncio.wait_for(asyncio.gather(run(), run()), timeout=1)


def test_the_default_client_is_rebuilt_in_a_new_event_loop() -> None:
    """A client pooled in a closed loop is not reused in the next one."""
    config = OPAConfig(
        authentication=AuthenticationDummy(), opa_host="http://localhost:8181"
    )
    middleware = OPAMiddleware(app=AsyncMock(), config=config)

    async def take_client() -> OPAClient:
        return middleware.opa_client

    # Fresh loops: nest_asyncio makes asyncio.run reuse the current one.
    clients = []
    for _ in range(2):
        loop = asyncio.new_event_loop()
        clients.append(loop.run_until_complete(take_client()))
        loop.close()
    first, second = clients

    assert first is not second


def test_the_default_client_serves_two_test_clients_in_a_row(
    opa_server: str,
) -> None:
    """Each ``with TestClient(app)`` runs its own loop; both get a decision."""
    config = OPAConfig(
        authentication=AuthenticationDummy(), opa_host=opa_server
    )
    app = FastAPI()
    app.add_middleware(OPAMiddleware, config=config)

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"msg": "success"}

    for _ in range(2):
        with TestClient(app) as client:
            assert client.get("/").status_code == 200


@pytest.mark.asyncio
async def test_the_default_client_is_closed_at_shutdown() -> None:
    """Starlette builds the middleware, so it closes its own client."""
    config = OPAConfig(
        authentication=AuthenticationDummy(), opa_host="http://localhost:8181"
    )

    async def lifespan_app(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "lifespan.shutdown.complete"})

    middleware = OPAMiddleware(app=lifespan_app, config=config)
    client = middleware.opa_client
    assert isinstance(client, httpx.AsyncClient)

    await middleware({"type": "lifespan"}, AsyncMock(), AsyncMock())

    assert client.is_closed


def test_a_failing_client_surfaces_as_a_server_error() -> None:
    """Transport errors propagate, as they did with the blocking client."""
    config = OPAConfig(
        authentication=AuthenticationDummy(),
        opa_host="http://localhost:8181",
        opa_client=FakeOPAClient(error=httpx.ConnectError("OPA is down")),
    )
    app = FastAPI()
    app.add_middleware(OPAMiddleware, config=config)

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"msg": "success"}

    response = TestClient(app, raise_server_exceptions=False).get("/")
    assert response.status_code == 500
