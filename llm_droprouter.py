"""Use the models on DropRouter (https://droprouter.com) from LLM."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Literal

import click
import llm
from llm.default_plugins.openai_models import AsyncChat, Chat
from pydantic import Field

BASE_URL = "https://droprouter.com/v1"
KEY_NAME = "droprouter"
KEY_ENV_VAR = "DROPROUTER_API_KEY"
CACHE_SECONDS = 3600
EFFORTS = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


def get_models(refresh: bool = False) -> list[dict]:
    """The public model list, saved for an hour because LLM asks for it on every command."""
    path = llm.user_dir() / "droprouter_models.json"
    try:
        saved = json.loads(path.read_text("utf-8"))
        fresh = 0 <= time.time() - path.stat().st_mtime < CACHE_SECONDS
    except (OSError, ValueError):
        saved, fresh = None, False
    if saved and fresh and not refresh:
        return saved
    # The list is public, so no key is sent.
    request = urllib.request.Request(f"{BASE_URL}/models", headers={"User-Agent": "llm-droprouter"})
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            models = json.load(response)["data"]
    except (OSError, ValueError, KeyError):
        if refresh:
            raise click.ClickException("Could not read DropRouter's model list. Try again.")
        # Other LLM commands must keep working offline.
        return saved or []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(models), "utf-8")
    return models


class Options(llm.Options):
    """The settings DropRouter accepts. It refuses requests with others."""

    max_tokens: int | None = Field(description="Most tokens to generate", ge=1, default=None)
    temperature: float | None = Field(description="Randomness, from 0 to 1", ge=0, le=1, default=None)
    top_p: float | None = Field(description="Nucleus sampling, from 0.01 to 1", ge=0.01, le=1, default=None)


class ReasoningOptions(Options):
    reasoning_effort: EFFORTS | None = Field(
        description="How long to think. `llm droprouter models` shows the levels each model has", default=None
    )


class _DropRouter:
    needs_key = KEY_NAME
    key_env_var = KEY_ENV_VAR

    def __init__(self, row: dict):
        chat = row["capabilities"]["endpoints"]["/v1/chat/completions"]
        super().__init__(
            model_id=f"droprouter/{row['id']}",
            model_name=row["id"],
            api_base=BASE_URL,
            headers={"User-Agent": "llm-droprouter"},
            can_stream=bool(chat.get("stream")),
            supports_tools=bool(chat.get("tools")),
        )
        self.Options = ReasoningOptions if efforts(row) else Options

    def get_client(self, key, *, async_=False):
        # A request that failed half way may still be charged, so don't send it again automatically.
        return super().get_client(key, async_=async_).with_options(max_retries=0)

    def __str__(self) -> str:
        return f"DropRouter: {self.model_id}"


class DropRouterChat(_DropRouter, Chat):
    pass


class DropRouterAsyncChat(_DropRouter, AsyncChat):
    pass


class DropRouterEmbedding(llm.EmbeddingModel):
    needs_key = KEY_NAME
    key_env_var = KEY_ENV_VAR

    def __init__(self, row: dict):
        self.model_id = f"droprouter/{row['id']}"
        self.model_name = row["id"]
        self.batch_size = row["capabilities"].get("max_batch_size") or 32

    def embed_batch(self, items, *, key=None):
        import openai  # Slow to import, so only when needed. LLM does the same.

        client = openai.OpenAI(api_key=self.get_key(key), base_url=BASE_URL, max_retries=0)
        result = client.embeddings.create(model=self.model_name, input=list(items), encoding_format="float")
        return ([float(n) for n in item.embedding] for item in result.data)


def efforts(row: dict) -> list[str]:
    chat = row["capabilities"]["endpoints"]["/v1/chat/completions"]
    return (chat.get("settings") or {}).get("reasoning_effort") or []


def chat_rows(models: list[dict]) -> list[dict]:
    return [
        row
        for row in models
        if row.get("type") == "chat" and "/v1/chat/completions" in row.get("capabilities", {}).get("endpoints", {})
    ]


@llm.hookimpl
def register_models(register):
    for row in chat_rows(get_models()):
        register(DropRouterChat(row), DropRouterAsyncChat(row))


@llm.hookimpl
def register_embedding_models(register):
    for row in get_models():
        if row.get("kind") == "embedding":
            register(DropRouterEmbedding(row))


@llm.hookimpl
def register_commands(cli):
    @cli.group()
    def droprouter():
        "Commands for the models on DropRouter"

    @droprouter.command()
    @click.option("-q", "--query", multiple=True, help="Only models whose ID or name contains this")
    @click.option("json_", "--json", is_flag=True, help="Output as JSON")
    def models(query, json_):
        "Show live models with their context, prices and reasoning levels"
        rows = [
            row
            for row in chat_rows(get_models(refresh=True))
            if all(q.lower() in f"{row['id']} {row.get('name', '')}".lower() for q in query)
        ]
        if json_:
            click.echo(json.dumps(rows, indent=2))
            return
        for row in rows:
            price = row["pricing"]
            click.echo(f"droprouter/{row['id']}")
            click.echo(f"  Context: {row.get('context_length', 0):,} tokens")
            click.echo(
                f"  Price per million tokens: ${price['input_per_million']:g} in, ${price['output_per_million']:g} out"
            )
            if efforts(row):
                click.echo(f"  Reasoning effort: {', '.join(efforts(row))}")
