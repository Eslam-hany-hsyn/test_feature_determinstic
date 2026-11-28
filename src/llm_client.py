#!/usr/bin/env python3
"""Shared LLM client utilities and configuration across dataset generation and evaluation."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from anthropic import (
    APIConnectionError as AnthropicConnectionError,
    APIStatusError as AnthropicAPIStatusError,
    APITimeoutError as AnthropicTimeoutError,
    Anthropic,
    AsyncAnthropic,
    RateLimitError as AnthropicRateLimitError,
)
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAI,
    RateLimitError,
)

DEFAULT_TIMEOUT_SECONDS = 120.0

PLATFORM = "gemini"
MODEL = "gemini-3.5-flash-lite"

PLATFORM_API_KEYS: dict[str, str] = {
    "chatgpt": "OPENAI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "grok": "XAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "xingchi": "XINGCHI_API_KEY",
}

# Supports OpenAI-compatible endpoints (including Gemini and Grok) plus Anthropic native API.
OPENAI_COMPATIBLE_BASE_URLS: dict[str, str | None] = {
    "chatgpt": None,
    "grok": "https://api.x.ai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "xingchi": "https://api.xingchiapi.com/v1",
}

XINGCHI_SETTINGS: dict[str, Any] = {
    "provider": "Xingchi (OpenAI-compatible Responses via OpenCode CLI)",
    "model": "gpt-6.1-sol",
    "base_url": "https://api.xingchiapi.com/v1",
    "wire_api": "responses",
    "reasoning_effort": "low",
    "instructions": (
        "Read only the supplied evidence. Do not invoke tools, access files or the web. "
        "Return the requested JSON."
    ),
}

_FALLBACK_OPENCODE = (
    r"C:\Users\lenovo\AppData\Local\Programs\ai.opencode.desktop\resources\opencode-cli.exe"
)


class ModelConfigurationError(ValueError):
    """Raised when the provider rejects the configured model or platform."""


class OpencodeProviderError(Exception):
    """Raised when an isolated OpenCode CLI provider invocation fails."""

    def __init__(
        self,
        message: str,
        *,
        http: int | None = None,
        retry_after: float = 0,
        fatal: bool = False,
    ) -> None:
        super().__init__(message)
        self.http = http
        self.status_code = http
        self.retry_after = retry_after
        self.fatal = fatal


def validate_platform(platform: str) -> None:
    """Ensure the selected platform is supported."""
    supported_platforms = set(PLATFORM_API_KEYS)
    if platform not in supported_platforms:
        supported = ", ".join(sorted(supported_platforms))
        raise ModelConfigurationError(
            f"Platform {platform!r} does not exist. Choose one of: {supported}."
        )


def _looks_like_env_var_name(value: str) -> bool:
    """Return True if value looks like an uppercase environment variable identifier."""
    return bool(re.fullmatch(r"[A-Z][A-Z0-9_]*", value))


def resolve_api_key(platform: str, api_key: str | None = None) -> str:
    """Resolve provider API key from explicit override, environment (.env), or inline literal."""
    validate_platform(platform)
    if api_key:
        return api_key
    load_dotenv()
    configured = PLATFORM_API_KEYS[platform].strip()
    if configured and not _looks_like_env_var_name(configured):
        return configured
    resolved = os.getenv(configured) if configured else None
    if not resolved:
        raise RuntimeError(
            f"{configured} is not set. Add it to the .env file for platform {platform!r}."
        )
    return resolved


def is_model_not_found_error(exc: Exception) -> bool:
    """Recognize provider responses for a model that is unavailable."""
    status_code = getattr(exc, "status_code", None)
    message = str(exc).casefold()
    return status_code == 404 or (
        "model" in message
        and any(
            phrase in message
            for phrase in ("not found", "does not exist", "not available", "unknown")
        )
    )


def is_retryable_network_error(exc: Exception) -> bool:
    """Check if an exception is a transient network or rate-limit error."""
    if isinstance(
        exc,
        (
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
            AnthropicConnectionError,
            AnthropicTimeoutError,
            AnthropicRateLimitError,
            asyncio.TimeoutError,
        ),
    ):
        return True
    if isinstance(exc, (APIStatusError, AnthropicAPIStatusError)):
        return exc.status_code == 429 or exc.status_code >= 500
    if isinstance(exc, OpencodeProviderError):
        return not exc.fatal and (
            exc.http is None or exc.http == 429 or exc.http >= 500
        )
    return False


def raw_completion_text(response: Any) -> str:
    """Extract text content from an OpenAI-compatible completion response."""
    content = response.choices[0].message.content
    if not content:
        raise ValueError("LLM response contained no message content")
    return content


def parse_json_response(raw_response: str) -> Any:
    """Extract and parse the outermost JSON object from a model response."""
    text = raw_response.strip()
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
        text = text[start_idx : end_idx + 1]
    return json.loads(text)


def resolve_base_url(platform: str, base_url: str | None = None) -> str | None:
    """Resolve explicit, configured, or environment-provided OpenAI-compatible base URL."""
    validate_platform(platform)
    if base_url:
        return base_url
    configured = OPENAI_COMPATIBLE_BASE_URLS.get(platform)
    if configured:
        return configured
    if platform == "chatgpt":
        load_dotenv()
        env_url = os.getenv("OPENAI_BASE_URL")
        return env_url.strip() if env_url else None
    return None


def _build_openai_client_options(
    platform: str,
    api_key: str,
    timeout: float,
    max_retries: int,
    base_url: str | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "api_key": api_key,
        "max_retries": max_retries,
        "timeout": timeout,
    }
    resolved_url = resolve_base_url(platform, base_url=base_url)
    if resolved_url:
        options["base_url"] = resolved_url
    return options


def _find_opencode() -> str | None:
    """Locate the installed OpenCode CLI executable."""
    configured = os.environ.get("OPENCODE_CLI_PATH")
    if configured:
        if os.path.basename(configured).lower() == "opencode.exe":
            sibling = Path(configured).parent / "resources" / "opencode-cli.exe"
            if sibling.is_file():
                return str(sibling)
        if os.path.isfile(configured):
            return configured
    return (
        shutil.which("opencode-cli")
        or shutil.which("opencode")
        or (_FALLBACK_OPENCODE if os.path.isfile(_FALLBACK_OPENCODE) else None)
    )


def call_opencode(
    body: dict[str, Any],
    timeout: float,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Execute an isolated OpenCode CLI request against the Xingchi provider."""
    binary = _find_opencode()
    key = api_key or os.environ.get("XINGCHI_API_KEY")
    if not binary or not key:
        raise OpencodeProviderError("Requires opencode-cli and XINGCHI_API_KEY", fatal=True)

    keep = {
        "path", "systemroot", "windir", "comspec", "pathext", "temp", "tmp",
        "home", "userprofile", "appdata", "localappdata", "programfiles",
        "programfiles(x86)", "programdata", "username", "userdomain",
        "systemdrive", "homedrive", "homepath", "ssl_cert_file", "ssl_cert_dir",
    }
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    effective_base_url = base_url or XINGCHI_SETTINGS["base_url"]
    effective_model = model or XINGCHI_SETTINGS["model"]
    instructions = body.get("instructions") or XINGCHI_SETTINGS["instructions"]
    prompt_input = body.get("input", "")
    schema = body.get("schema")

    config_payload = {
        "$schema": "https://opencode.ai/config.json",
        "permission": {"*": "deny"},
        "provider": {
            "xingchi": {
                "name": "Xingchi",
                "npm": "@ai-sdk/openai",
                "options": {
                    "baseURL": effective_base_url,
                    "apiKey": "{env:XINGCHI_API_KEY}",
                    "headers": {
                        "x-openai-actor-authorization": "local-image-extension",
                    },
                },
                "models": {
                    effective_model: {
                        "name": effective_model,
                        "options": {
                            "reasoningEffort": XINGCHI_SETTINGS["reasoning_effort"],
                            "store": False,
                        },
                    }
                },
            }
        },
    }
    env["XINGCHI_API_KEY"] = key
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config_payload, ensure_ascii=False)

    full_prompt = f"{instructions}\n\n{prompt_input}"
    if schema is not None:
        schema_str = json.dumps(schema, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        full_prompt += f"\n\nReturn ONLY valid JSON matching this schema:\n{schema_str}"

    args = [
        binary,
        "run",
        "--standalone",
        "--archived",
        "--format",
        "json",
        "--model",
        f"xingchi/{effective_model}",
    ]

    with tempfile.TemporaryDirectory(prefix="abcd-eval-", ignore_cleanup_errors=True) as tmp:
        cwd = Path(tmp) / "case"
        cwd.mkdir()
        try:
            proc = subprocess.run(
                args,
                cwd=cwd,
                env=env,
                input=full_prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise OpencodeProviderError("OpenCode request timed out") from None

        events = []
        for line in proc.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue

        if proc.returncode:
            messages = [
                str(e.get("error") or e.get("message") or "")
                for e in events
                if e.get("type") == "error"
            ]
            detail = messages[-1] if messages else (proc.stderr.strip().splitlines()[-1:] or ["no diagnostic"])
            detail_str = str(detail).replace(key, "[redacted]")[:800]
            code = next((i for i in (401, 403, 400, 404, 429, 502, 503) if str(i) in detail_str), None)
            raise OpencodeProviderError(
                "OpenCode: " + detail_str,
                http=code,
                fatal=code in (400, 401, 403, 404),
            )

        text_parts: list[str] = []
        usage: Any = None
        session_id: str | None = None
        for event in events:
            if not session_id and event.get("sessionID"):
                session_id = str(event["sessionID"])
            etype = event.get("type")
            if etype == "text":
                part = event.get("part") or {}
                text = part.get("text") if isinstance(part, dict) else event.get("text")
                if text:
                    text_parts.append(str(text))
            elif etype == "step_finish":
                part = event.get("part") or {}
                if isinstance(part, dict) and part.get("tokens") is not None:
                    usage = part["tokens"]
            elif etype == "error":
                msg = str(event.get("error") or event.get("message") or "")
                raise OpencodeProviderError("OpenCode: " + msg.replace(key, "[redacted]")[:800])

        content = "".join(text_parts).strip()
        if not content:
            raise OpencodeProviderError("OpenCode did not emit any text response")
        return {"content": content, "usage": usage, "response_id": session_id}


def _format_messages_for_opencode(messages: list[dict[str, Any]]) -> tuple[str, str]:
    """Convert chat messages into OpenCode instructions and input text."""
    system_parts: list[str] = []
    other_parts: list[tuple[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = msg.get("content", "")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if role == "system":
            system_parts.append(text)
        else:
            other_parts.append((role, text))

    instructions = "\n\n".join(system_parts) if system_parts else XINGCHI_SETTINGS["instructions"]
    if len(other_parts) == 1 and other_parts[0][0] == "user":
        prompt_input = other_parts[0][1]
    else:
        prompt_input = "\n\n".join(f"{role.upper()}: {text}" for role, text in other_parts)
    return instructions, prompt_input


def _extract_schema_from_response_format(response_format: Any) -> dict[str, Any] | None:
    """Extract JSON Schema dict from OpenAI-style response_format if present."""
    if not isinstance(response_format, dict):
        return None
    if response_format.get("type") == "json_schema":
        json_schema = response_format.get("json_schema")
        if isinstance(json_schema, dict) and isinstance(json_schema.get("schema"), dict):
            return json_schema["schema"]
        if isinstance(response_format.get("schema"), dict):
            return response_format["schema"]
    return None


def _build_opencode_completion_response(result: dict[str, Any]) -> Any:
    """Wrap call_opencode output in an OpenAI chat.completions-compatible response object."""
    return SimpleNamespace(
        id=result.get("response_id"),
        usage=result.get("usage"),
        choices=[SimpleNamespace(message=SimpleNamespace(content=result["content"]))],
    )


class _SyncOpencodeCompletions:
    def __init__(self, api_key: str, timeout: float, base_url: str | None) -> None:
        self._api_key = api_key
        self._timeout = timeout
        self._base_url = base_url

    def create(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]],
        response_format: Any = None,
        timeout: float | None = None,
        **_: Any,
    ) -> Any:
        instructions, prompt_input = _format_messages_for_opencode(messages)
        body: dict[str, Any] = {
            "instructions": instructions,
            "input": prompt_input,
            "schema": _extract_schema_from_response_format(response_format),
        }
        result = call_opencode(
            body,
            timeout=timeout if timeout is not None else self._timeout,
            api_key=self._api_key,
            base_url=self._base_url,
            model=model,
        )
        return _build_opencode_completion_response(result)


class _SyncOpencodeClient:
    """Synchronous OpenAI-compatible wrapper backed by isolated OpenCode CLI calls."""

    def __init__(self, api_key: str, timeout: float, base_url: str | None = None) -> None:
        self.chat = SimpleNamespace(
            completions=_SyncOpencodeCompletions(api_key=api_key, timeout=timeout, base_url=base_url)
        )

    def close(self) -> None:
        """No persistent connections to close."""


class _AsyncOpencodeCompletions:
    def __init__(self, sync_completions: _SyncOpencodeCompletions) -> None:
        self._sync = sync_completions

    async def create(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]],
        response_format: Any = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        return await asyncio.to_thread(
            self._sync.create,
            model=model,
            messages=messages,
            response_format=response_format,
            timeout=timeout,
            **kwargs,
        )


class _AsyncOpencodeClient:
    """Asynchronous OpenAI-compatible wrapper backed by isolated OpenCode CLI calls."""

    def __init__(self, api_key: str, timeout: float, base_url: str | None = None) -> None:
        sync_completions = _SyncOpencodeCompletions(api_key=api_key, timeout=timeout, base_url=base_url)
        self.chat = SimpleNamespace(completions=_AsyncOpencodeCompletions(sync_completions))

    async def close(self) -> None:
        """No persistent connections to close."""


def create_async_client(
    platform: str,
    api_key: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = 0,
    base_url: str | None = None,
) -> Any:
    """Instantiate an async LLM client matching the project's provider configuration."""
    validate_platform(platform)
    if platform == "claude":
        return AsyncAnthropic(api_key=api_key, max_retries=max_retries, timeout=timeout)
    if platform == "xingchi":
        resolved_url = resolve_base_url(platform, base_url=base_url)
        return _AsyncOpencodeClient(api_key=api_key, timeout=timeout, base_url=resolved_url)
    client_options = _build_openai_client_options(
        platform=platform,
        api_key=api_key,
        timeout=timeout,
        max_retries=max_retries,
        base_url=base_url,
    )
    return AsyncOpenAI(**client_options)


def create_sync_client(
    platform: str,
    api_key: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = 1,
    base_url: str | None = None,
) -> Any:
    """Instantiate a synchronous LLM client matching the project's provider configuration."""
    validate_platform(platform)
    if platform == "claude":
        return Anthropic(api_key=api_key, max_retries=max_retries, timeout=timeout)
    if platform == "xingchi":
        resolved_url = resolve_base_url(platform, base_url=base_url)
        return _SyncOpencodeClient(api_key=api_key, timeout=timeout, base_url=resolved_url)
    client_options = _build_openai_client_options(
        platform=platform,
        api_key=api_key,
        timeout=timeout,
        max_retries=max_retries,
        base_url=base_url,
    )
    return OpenAI(**client_options)
