import asyncio
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from threading import Thread

import llm
import pytest
from click.testing import CliRunner
from llm.cli import cli

import llm_droprouter as plugin


def chat(model, **settings):
    route = {"stream": True, "tools": model != "plain", "settings": settings}
    return {
        "id": model,
        "name": model.title(),
        "type": "chat",
        "kind": "text",
        "context_length": 128000,
        "pricing": {"input_per_million": 1.5, "output_per_million": 6},
        "capabilities": {"endpoints": {"/v1/chat/completions": route}},
    }


LIST = {
    "data": [
        chat("thinker", reasoning_effort=["low", "high"]),
        chat("plain"),
        {"id": "vectors", "kind": "embedding", "capabilities": {"max_batch_size": 16}},
        {"id": "picture", "kind": "image", "type": "image", "capabilities": {}},
    ]
}


@pytest.fixture(autouse=True)
def catalog(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path))
    monkeypatch.setenv("DROPROUTER_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []
    answers = {"list": LIST}

    def urlopen(request, timeout):
        calls.append(request)
        if isinstance(answers["list"], Exception):
            raise answers["list"]
        return BytesIO(json.dumps(answers["list"]).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    answers["calls"] = calls
    return answers


@pytest.fixture
def api(monkeypatch):
    """A local stand-in for DropRouter that records each request."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], body))
            usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
            if self.path == "/v1/embeddings":
                answer = {
                    "object": "list",
                    "model": "vectors",
                    "usage": usage,
                    "data": [
                        {"object": "embedding", "index": i, "embedding": [i, 0.5]} for i, _ in enumerate(body["input"])
                    ],
                }
            else:
                answer = {
                    "id": "1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": body["model"],
                    "usage": usage,
                    "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}
                    ],
                }
            data = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(plugin, "BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    yield seen
    server.shutdown()


def test_registers_chat_and_embedding_models():
    ids = [m.model_id for m in llm.get_models()]
    assert "droprouter/thinker" in ids and "droprouter/plain" in ids
    assert "droprouter/picture" not in ids and "droprouter/vectors" not in ids
    assert llm.get_embedding_model("droprouter/vectors").batch_size == 16
    assert llm.get_model("droprouter/thinker").supports_tools
    assert not llm.get_model("droprouter/plain").supports_tools


def test_list_is_public_and_saved(catalog):
    plugin.get_models()
    plugin.get_models()
    (request,) = catalog["calls"]
    assert request.full_url == "https://droprouter.com/v1/models"
    assert not request.has_header("Authorization")


def test_offline_keeps_the_saved_list(catalog, tmp_path):
    catalog["list"] = OSError("offline")
    assert plugin.get_models() == []
    catalog["list"] = LIST
    plugin.get_models()
    os.utime(tmp_path / "droprouter_models.json", (0, 0))
    catalog["list"] = OSError("offline")
    assert len(plugin.get_models()) == 4


def test_prompt_sends_only_accepted_fields(api):
    model = llm.get_model("droprouter/thinker")
    response = model.prompt("Hi", system="Be brief", stream=False, reasoning_effort="low", max_tokens=50)
    assert response.text() == "Hello"
    assert response.usage().input == 5
    path, key, body = api[0]
    assert (path, key) == ("/v1/chat/completions", "Bearer test-key")
    assert body == {
        "model": "thinker",
        "stream": False,
        "reasoning_effort": "low",
        "max_tokens": 50,
        "messages": [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}],
    }


def test_async_prompt(api):
    async def run():
        return await llm.get_async_model("droprouter/plain").prompt("Hi", stream=False).text()

    assert asyncio.run(run()) == "Hello"


def test_embeddings(api):
    assert list(llm.get_embedding_model("droprouter/vectors").embed_multi(["a", "b"])) == [[0, 0.5], [1, 0.5]]
    assert api[0][:2] == ("/v1/embeddings", "Bearer test-key")


def test_unsupported_options_stop_before_sending(api):
    with pytest.raises(Exception, match="reasoning_effort"):
        llm.get_model("droprouter/plain").prompt("Hi", reasoning_effort="low")
    with pytest.raises(Exception, match="seed"):
        llm.get_model("droprouter/thinker").prompt("Hi", seed=1)
    assert not api


def test_models_command():
    result = CliRunner().invoke(cli, ["droprouter", "models", "-q", "THINK"])
    assert result.exit_code == 0, result.output
    assert "droprouter/thinker\n" in result.output and "plain" not in result.output
    assert "$1.5 in, $6 out" in result.output and "low, high" in result.output


def test_models_command_reports_a_failed_refresh(catalog):
    catalog["list"] = OSError("offline")
    result = CliRunner().invoke(cli, ["droprouter", "models"])
    assert result.exit_code == 1 and "Could not read" in result.output
