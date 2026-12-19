"""Thin LLM provider layer. The agent works fully offline when no key is set.

Configure with environment variables (or Streamlit secrets, which the app copies
into the environment):

* ``ANTHROPIC_API_KEY``  -> Claude (default model ``claude-opus-5-5``)
* ``OPENAI_API_KEY``     -> OpenAI (default model ``gpt-4o-mini``)
* ``GEMINI_API_KEY``     -> Google Gemini via its OpenAI-compatible endpoint (default ``gemini-flash-latest``)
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
        kw = {"api_key": api_key, "max_retries": 5, "timeout": 90}
        self.client = OpenAI(base_url=base_url, **kw) if base_url else OpenAI(**kw)
        self._mode = "json_schema"  # downgraded automatically if the provider rejects it

    def json(self, prompt: str, schema: dict) -> dict:
        from openai import BadRequestError

        sys_msg = {"role": "system", "content": "Reply with one JSON object only, matching this JSON schema: "
                   + json.dumps(schema)}
        for mode in ("json_schema", "json_object", "plain"):
            if mode == "json_schema" and self._mode != "json_schema":
                continue
            if mode == "json_object" and self._mode == "plain":
                continue
            fmt = {"json_schema": {"type": "json_schema", "json_schema": {"name": "result", "schema": schema}},
                   "json_object": {"type": "json_object"}}.get(mode)
            try:
                kwargs = {"response_format": fmt} if fmt else {}
                resp = self.client.chat.completions.create(
                    model=self.model, messages=[sys_msg, {"role": "user", "content": prompt}], **kwargs)
                return _parse_json(resp.choices[0].message.content or "{}")
            except BadRequestError:
                self._mode = {"json_schema": "json_object", "json_object": "plain"}.get(mode, "plain")
                if mode == "plain":
                    raise
        raise RuntimeError("no JSON mode worked")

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
        gkey = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if gkey:
            return OpenAICompatClient("Gemini", gkey, override or "gemini-flash-latest",
                                      base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    except Exception:
        return None
    return None
