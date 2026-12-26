# llm-droprouter

Use [DropRouter](https://droprouter.com) models in [LLM](https://llm.datasette.io/). One key works with GPT, Claude, Gemini, GLM and more.

## Install

Needs LLM 0.38 or later.

```bash
llm install git+https://github.com/JaredStivala/llm-droprouter
llm keys set droprouter
```

Paste a key from [droprouter.com](https://droprouter.com/#api-keys). You can set `DROPROUTER_API_KEY` instead.

## Use

```bash
llm -m droprouter/claude-opus-5-6 'Three names for a pet pelican'
llm chat -m droprouter/glm-5.4
llm -m droprouter/gpt-6.3-astra -o reasoning_effort low 'Is 391 prime?'
```

Find a model, with its context length, live price and reasoning levels:

```bash
llm droprouter models -q claude
```

Embedding models work too:

```bash
llm embed -m droprouter/qwen3-embedding-4b -c 'Hello'
```

## What it adds

- Every live chat and embedding model, from a list that refreshes each hour. No YAML to edit.
- Tools, conversations, streaming and async for the models that have them.
- The options DropRouter accepts: `max_tokens`, `temperature`, `top_p` and, for models that think, `reasoning_effort`.

It doesn't support attachments or schemas.

## What it costs

DropRouter is a paid service with a prepaid balance. See [live prices](https://droprouter.com/models). New accounts can try any model with $1 of free credit, no card required, while credits last.

## What it sends

- Your prompts, tool definitions and tool results go to `https://droprouter.com/v1` with your key. DropRouter passes each request to a third-party supplier that runs the model. See [privacy](https://droprouter.com/#privacy).
- The plugin reads the public model list at `https://droprouter.com/v1/models`, without your key, and saves it in LLM's folder.
- It has no telemetry and does not update itself.

## Development

```bash
uv run --group test pytest
```

DropRouter makes this plugin. It is not affiliated with LLM or the companies that make the models.
