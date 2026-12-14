"""LLM access: one small protocol, one LangChain adapter, one JSON parser."""

import json
import os
from typing import Protocol

from .errors import LLMError


class JudgeClient(Protocol):
    """Anything that can turn a system + user prompt into text."""

    def complete(self, system: str, user: str) -> str: ...


def _response_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(block.get("text") or block.get("content") or "")
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def parse_evaluation(text: str) -> dict:
    """Parse the judge's JSON answer and reject anything unusable.

    A missing or non-numeric score is an error; it must never be read as 0.
    """
    body = text.strip()
    if "```" in body:
        body = body.split("```")[1]
        if body.startswith("json"):
            body = body[4:]
        body = body.strip()
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Judge did not return JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Judge JSON must be an object")
    score = data.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("Judge JSON has no numeric 'score'")
    rationale = data.get("rationale", "")
    evidence = data.get("evidence", [])
    red_flags = data.get("red_flags", [])
    if not isinstance(rationale, str):
        raise ValueError("Judge 'rationale' must be a string")
    for name, value in (("evidence", evidence), ("red_flags", red_flags)):
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"Judge {name!r} must be a list of strings")
    return {
        "score": max(0.0, min(float(score), 10.0)),
        "rationale": rationale.strip(),
        "evidence": evidence,
        "red_flags": red_flags,
    }


class LangChainClient:
    """Adapter over a LangChain chat model."""

    def __init__(self, model):
        self.model = model

    def complete(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        response = self.model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return _response_text(response.content)

    def validate(self) -> None:
        try:
            self.model.invoke("ping")
        except Exception as exc:
            raise LLMError(f"Provider validation failed: {exc}") from exc


def build_client(config: dict) -> LangChainClient:
    """Instantiate the configured provider, failing early on a missing key."""
    llm = config["llm"]
    env_name = llm["api_key_env"]
    api_key = os.getenv(env_name)
    provider = llm["provider"]

    if not api_key and provider != "openai_compatible":
        raise LLMError(f"Missing API key: set {env_name}")

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(
            model=llm["model"],
            temperature=llm["temperature"],
            google_api_key=api_key,
            max_retries=llm["max_retries"],
        )
    else:
        from langchain_openai import ChatOpenAI

        options = {
            "model": llm["model"],
            "temperature": llm["temperature"],
            "api_key": api_key or "not-needed",
            "max_retries": llm["max_retries"],
        }
        if provider == "openai_compatible":
            options["base_url"] = llm["base_url"]
        model = ChatOpenAI(**options)
    return LangChainClient(model)
