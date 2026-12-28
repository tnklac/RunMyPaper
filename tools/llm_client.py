"""Shared chat model factory supporting Gemini and OpenAI models."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
_OPENAI_MODEL_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-")
_OPENAI_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def is_openai_model(model_name: str) -> bool:
    """Return True if model_name refers to an OpenAI model."""
    normalized = (model_name or "").strip().lower()
    if normalized.startswith("openai:"):
        return True
    if normalized.startswith(("google:", "gemini-")):
        return False
    return normalized.startswith(_OPENAI_MODEL_PREFIXES)


def resolve_model_name(explicit: str | None, env_var: str, default: str) -> str:
    """Resolve model name with precedence: explicit -> env_var -> default."""
    load_dotenv(_ENV_PATH)
    if explicit is not None and explicit.strip():
        return explicit.strip()
    env_value = os.getenv(env_var)
    if env_value is not None and env_value.strip():
        return env_value.strip()
    return default


def _strip_provider_prefix(model_name: str) -> str:
    cleaned = model_name.strip()
    lowered = cleaned.lower()
    for prefix in ("openai:", "google:"):
        if lowered.startswith(prefix):
            return cleaned[len(prefix):]
    return cleaned


def load_chat_model(
    model_name: str,
    *,
    timeout: float = 120.0,
    thinking_level: str = "medium",
    max_retries: int = 3,
):
    """Instantiate a LangChain chat model for Gemini or OpenAI."""
    load_dotenv(_ENV_PATH)
    clean_name = _strip_provider_prefix(model_name)

    if is_openai_model(model_name):
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "langchain-openai is required for OpenAI models. Install it with `pip install langchain-openai`."
            ) from exc

        kwargs: dict = {
            "model": clean_name,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        if clean_name.lower().startswith(_OPENAI_REASONING_PREFIXES) and thinking_level:
            kwargs["reasoning_effort"] = thinking_level
        return ChatOpenAI(**kwargs)

    return ChatGoogleGenerativeAI(
        model=clean_name,
        thinking_level=thinking_level,
        max_retries=max_retries,
        timeout=timeout,
    )
