#!/usr/bin/env python3
"""Pluggable state extraction strategies for unresolved conversational variables."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping, Sequence

from src.llm_client import (
    MODEL,
    PLATFORM,
    create_sync_client,
    is_retryable_network_error,
    parse_json_response,
    raw_completion_text,
    resolve_api_key,
)


class BaseStateExtractor(ABC):
    """Interface for resolving unresolved conversational variables from clean dialogue."""

    is_llm_backed: bool = True

    @abstractmethod
    def extract(
        self,
        transcript_text: str,
        needed_variables: Mapping[str, Mapping[str, Any]],
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Extract only the specified missing variables from the clean transcript."""


class NullStateExtractor(BaseStateExtractor):
    """Zero-LLM deterministic extractor that refuses to invoke any model."""

    is_llm_backed: bool = False

    def extract(
        self,
        transcript_text: str,
        needed_variables: Mapping[str, Mapping[str, Any]],
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {}


class MockStateExtractor(BaseStateExtractor):
    """Deterministic test extractor with call logging for verifying lazy resolution."""

    is_llm_backed: bool = True

    def __init__(
        self,
        responses: Mapping[str, Any] | Callable[[str, list[str], Mapping[str, Any] | None], dict[str, Any]] | None = None,
    ) -> None:
        self._responses = responses if responses is not None else {}
        self.calls: list[list[str]] = []

    def extract(
        self,
        transcript_text: str,
        needed_variables: Mapping[str, Mapping[str, Any]],
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        requested_keys = list(needed_variables.keys())
        self.calls.append(requested_keys)

        if callable(self._responses):
            raw = self._responses(transcript_text, requested_keys, context)
            return {k: raw[k] for k in requested_keys if k in raw}

        return {k: self._responses[k] for k in requested_keys if k in self._responses}


def _is_daily_quota_error(exc: Exception) -> bool:
    """Return True if a 429 error indicates daily quota exhaustion rather than transient RPM."""
    msg = str(exc).casefold()
    return (
        getattr(exc, "status_code", None) == 429
        and any(tok in msg for tok in ("perday", "per day", "daily", "requestsperday"))
    )


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    """Extract provider-suggested retry delay in seconds from 429 error body or headers."""
    msg = str(exc)
    match = re.search(
        r"(?:retry\s+in|retrydelay['\"]?\s*[:=]\s*['\"]?)\s*(\d+(?:\.\d+)?)s?",
        msg,
        flags=re.IGNORECASE,
    )
    if match:
        return float(match.group(1))
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers and hasattr(headers, "get"):
        raw_after = headers.get("retry-after") or headers.get("Retry-After")
        if raw_after is not None:
            try:
                return float(str(raw_after).strip())
            except ValueError:
                pass
    return None


class LLMStateExtractor(BaseStateExtractor):
    """Minimal constrained LLM extractor requesting strictly needed variables as JSON Schema."""

    is_llm_backed: bool = True

    def __init__(
        self,
        platform: str = PLATFORM,
        model: str = MODEL,
        api_key: str | None = None,
        api_keys: Sequence[str] | None = None,
        base_url: str | None = None,
        client: Any | None = None,
        clients: Sequence[Any] | None = None,
        timeout: float = 60.0,
        max_retries: int = 4,
    ) -> None:
        self.platform = platform
        self.model = model
        self.api_key = api_key
        self.api_keys = [k.strip() for k in (api_keys or []) if k and k.strip()]
        self.base_url = base_url
        self._client = client
        self._clients: list[Any] = list(clients) if clients else ([client] if client is not None else [])
        self.timeout = timeout
        self.max_retries = max_retries
        self._client_lock = threading.Lock()
        self._rr_index = 0
        self._exhausted_indices: set[int] = set()
        self._json_schema_supported = True
        self.calls: list[list[str]] = []

    def _get_clients(self) -> list[Any]:
        if not self._clients:
            with self._client_lock:
                if not self._clients:
                    keys = list(dict.fromkeys(self.api_keys))
                    if not keys:
                        keys = [resolve_api_key(self.platform, self.api_key)]
                    self._clients = [
                        create_sync_client(
                            platform=self.platform,
                            api_key=k,
                            timeout=self.timeout,
                            max_retries=0,
                            base_url=self.base_url,
                        )
                        for k in keys
                    ]
                    self._client = self._clients[0]
        return self._clients

    def _pick_client(self, clients: list[Any]) -> tuple[int, Any]:
        with self._client_lock:
            n = len(clients)
            for _ in range(n):
                idx = self._rr_index % n
                self._rr_index += 1
                if idx not in self._exhausted_indices:
                    return idx, clients[idx]
        raise RuntimeError("All configured API keys have exhausted their daily quota (429).")

    @staticmethod
    def build_json_schema(needed_variables: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        """Construct a strict JSON Schema requesting ONLY the missing variable keys."""
        properties: dict[str, Any] = {}
        required: list[str] = []

        for var_name, spec in needed_variables.items():
            var_type = spec.get("type", "string")
            json_type: list[str] | str
            if var_type == "boolean":
                json_type = ["boolean", "null"]
            elif var_type == "number":
                json_type = ["number", "null"]
            else:
                json_type = ["string", "null"]

            prop: dict[str, Any] = {"type": json_type}
            if spec.get("description"):
                prop["description"] = str(spec["description"])
            if spec.get("allowed_values"):
                prop["enum"] = [*list(spec["allowed_values"]), None]

            properties[var_name] = prop
            required.append(var_name)

        return {
            "name": "dialogue_variable_extraction",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        }

    def _call_with_retry(self, fn: Callable[[Any], Any]) -> Any:
        """Invoke provider API with round-robin key rotation, failover, and backoff."""
        clients = self._get_clients()
        last_exc: Exception | None = None
        max_attempts = max(self.max_retries + 1, len(clients) * 2)
        for attempt in range(max_attempts):
            idx, client = self._pick_client(clients)
            try:
                return fn(client)
            except Exception as exc:
                last_exc = exc
                if _is_daily_quota_error(exc):
                    with self._client_lock:
                        self._exhausted_indices.add(idx)
                        remaining = len(clients) - len(self._exhausted_indices)
                    if remaining > 0:
                        continue
                    raise
                if not is_retryable_network_error(exc) or attempt >= max_attempts - 1:
                    raise
                # Rotate immediately if another active key exists, else sleep
                with self._client_lock:
                    active_count = len(clients) - len(self._exhausted_indices)
                if active_count > 1 and attempt == 0:
                    continue
                delay = min(30.0, 1.5 * (2 ** min(attempt, 4))) + random.uniform(0.0, 0.5)
                if getattr(exc, "status_code", None) == 429:
                    hinted_delay = _extract_retry_delay_seconds(exc)
                    if hinted_delay is not None:
                        delay = min(65.0, max(delay, hinted_delay + 0.5))
                    else:
                        # Bare 429 without RetryInfo: ensure cumulative backoff clears a 60s RPM window
                        delay = max(delay, min(45.0, 6.0 * (attempt + 1)))
                time.sleep(delay)
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("LLM call failed without exception details.")

    def extract(
        self,
        transcript_text: str,
        needed_variables: Mapping[str, Mapping[str, Any]],
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not needed_variables:
            return {}

        requested_keys = list(needed_variables.keys())
        with self._client_lock:
            self.calls.append(requested_keys)

        schema_spec = self.build_json_schema(needed_variables)
        variable_hints = {
            name: {
                "type": spec.get("type", "string"),
                "allowed_values": spec.get("allowed_values"),
                "description": spec.get("description") or spec.get("source_description"),
            }
            for name, spec in needed_variables.items()
        }

        system_prompt = (
            "You are a precise state-extraction utility for customer support transcripts. "
            "Extract ONLY the requested variables based strictly on customer/agent dialogue. "
            "For boolean customer-intent or customer-behavior variables (e.g., whether the customer "
            "wants to pay a bill, escalates to a manager, remains unhappy, or confirms a future action), "
            "if the dialogue proceeds/ends without the customer expressing or requesting that intent, return false. "
            "For factual quantities, dates, receipts, or packaging details that are NOT mentioned or clearly "
            "implied in the dialogue, return null. Do NOT guess or fabricate factual numbers/dates."
        )
        user_prompt = (
            "Extract ONLY these variables as a JSON object:\n"
            f"{json.dumps(variable_hints, ensure_ascii=False, indent=2)}\n\n"
            "Clean Conversation Transcript (dialogue only):\n"
            f"{transcript_text}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        if self.platform == "claude":
            resp = self._call_with_retry(
                lambda c: c.messages.create(
                    model=self.model,
                    max_tokens=512,
                    temperature=0,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
            )
            raw_text = "".join(
                b.text for b in resp.content if getattr(b, "type", None) == "text"
            )
        else:
            if self._json_schema_supported:
                try:
                    resp = self._call_with_retry(
                        lambda c: c.chat.completions.create(
                            model=self.model,
                            temperature=0,
                            messages=messages,
                            response_format={"type": "json_schema", "json_schema": schema_spec},
                        )
                    )
                except Exception as exc:
                    if getattr(exc, "status_code", None) != 400:
                        raise
                    self._json_schema_supported = False
                    resp = self._call_with_retry(
                        lambda c: c.chat.completions.create(
                            model=self.model,
                            temperature=0,
                            messages=messages,
                            response_format={"type": "json_object"},
                        )
                    )
            else:
                resp = self._call_with_retry(
                    lambda c: c.chat.completions.create(
                        model=self.model,
                        temperature=0,
                        messages=messages,
                        response_format={"type": "json_object"},
                    )
                )
            raw_text = raw_completion_text(resp)

        parsed = parse_json_response(raw_text)
        if not isinstance(parsed, dict):
            return {}
        return {k: parsed.get(k) for k in requested_keys if parsed.get(k) is not None}
