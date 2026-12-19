"""Thin LLM provider layer. The agent works fully offline when no key is set.

Configure with environment variables (or Streamlit secrets, which the app copies
into the environment):

* ``ANTHROPIC_API_KEY``  -> Claude (default model ``claude-opus-5-5``)
* ``OPENAI_API_KEY``     -> OpenAI (default model ``gpt-4o-mini``)
* ``GEMINI_API_KEY``     -> Google Gemini via its OpenAI-compatible endpoint (default ``gemini-2.0-flash``)
* ``LLM_MODEL``          -> optional model override
"""
from __future__ import annotations

import json
import os
import re


class LLMClient:
    provider: str
    model: str

    @property
    def label(self) -> str:
        return f"{self.provider}: {self.model}"

    def json(self, prompt: str, schema: dict) -> dict:  # pragma: no cover - network
        raise NotImplementedError

    def text(self, prompt: str, system: str = "") -> str:  # pragma: no cover - network
        raise NotImplementedError


class AnthropicClient(LLMClient):
    provider = "Claude"

    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or "claude-opus-5-5"

    def json(self, prompt: str, schema: dict) -> dict:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        )
        text = next(b.text for b in resp.content if b.type == "text")
        return json.loads(text)

    def text(self, prompt: str, system: str = "") -> str:
        kwargs = {"system": system} if system else {}
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},
            **kwargs,
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()


class OpenAICompatClient(LLMClient):
    def __init__(self, provider: str, api_key: str, model: str, base_url: str | None = None):
        from openai import OpenAI

        self.provider = provider
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

    def json(self, prompt: str, schema: dict) -> dict:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": "Reply with one JSON object matching this schema: " + json.dumps(schema)},
                      {"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        return _parse_json(resp.choices[0].message.content or "{}")

    def text(self, prompt: str, system: str = "") -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        resp = self.client.chat.completions.create(model=self.model, messages=msgs)
        return (resp.choices[0].message.content or "").strip()


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


def get_client() -> LLMClient | None:
    """Return a configured client, or None to run offline."""
    override = os.environ.get("LLM_MODEL") or None
    try:
        if os.environ.get("ANTHROPIC_API_KEY"):
            return AnthropicClient(override)
        if os.environ.get("OPENAI_API_KEY"):
            return OpenAICompatClient("OpenAI", os.environ["OPENAI_API_KEY"], override or "gpt-4o-mini")
        if os.environ.get("GEMINI_API_KEY"):
            return OpenAICompatClient("Gemini", os.environ["GEMINI_API_KEY"], override or "gemini-2.0-flash",
                                      base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    except Exception:
        return None
    return None
