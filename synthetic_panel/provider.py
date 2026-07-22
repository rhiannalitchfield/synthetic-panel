"""
Model providers.

Two backends ship:

    MockProvider     — no network, no key, no spend. Deterministic given a
        seed. Used by the tests and by `--provider mock` so the whole
        pipeline can be exercised from a clean clone.

    AnthropicProvider — real calls via stdlib urllib, with retries on 429 and
        5xx.

A BudgetGuard wraps whichever one you pick. Panel runs multiply fast: 500
agents times 8 questions is 4,000 calls, and the difference between that and
an accidental 40,000 is one mistyped flag.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional, Protocol


DEFAULT_MODEL = "claude-haiku-4-5"
API_URL = "https://api.anthropic.com/v1/messages"


# ──────────────────────────────────────────────────────────────────────
# Model-specific request rules
# ──────────────────────────────────────────────────────────────────────
#
# Two families of model-specific behavior matter here, and getting either
# wrong is expensive rather than merely broken.
#
# Sampling parameters were removed on the newest models: sending
# `temperature` to Opus 4.8 returns a 400. Prefix matching, because model
# ids may carry a date suffix.
NO_SAMPLING_PARAMS = (
    "claude-opus-4-8", "claude-opus-4-7",
    "claude-fable-5", "claude-mythos-5",
    "claude-sonnet-5",
)

# Models where thinking runs unless explicitly disabled. This is the
# expensive one. A survey answer is one line; thinking on a one-line answer
# multiplies output tokens across every call in the panel, and on a
# 2,000-call run that is the difference between a couple of dollars and a
# couple of hundred. Nothing errors, the bill just arrives.
THINKING_ON_BY_DEFAULT = ("claude-sonnet-5",)

# Models where thinking cannot be turned off at all. An explicit disable
# returns a 400, so these models are simply a poor fit for this workload.
THINKING_ALWAYS_ON = ("claude-fable-5", "claude-mythos-5")


def _matches(model: str, family: tuple[str, ...]) -> bool:
    return any(model.startswith(prefix) for prefix in family)


def build_payload(
    model: str,
    system: str,
    user: str,
    max_tokens: int = 256,
    temperature: Optional[float] = None,
) -> dict:
    """
    Build the request body for one call, respecting per-model rules.

    Kept separate from the transport so the rules can be tested without a
    network call or an API key.
    """
    payload: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }

    if temperature is not None and not _matches(model, NO_SAMPLING_PARAMS):
        payload["temperature"] = temperature

    # Turn thinking off wherever it would otherwise run. Models that cannot
    # disable it are left alone, since sending the field would 400.
    if _matches(model, THINKING_ON_BY_DEFAULT) and not _matches(model, THINKING_ALWAYS_ON):
        payload["thinking"] = {"type": "disabled"}

    return payload


def thinking_warning(model: str) -> Optional[str]:
    """A warning to surface before a live run, or None if the model is fine."""
    if _matches(model, THINKING_ALWAYS_ON):
        return (
            f"{model} cannot disable thinking, so every one of your calls will "
            f"pay for reasoning on a single-line survey answer. Expect output "
            f"token counts an order of magnitude above the estimate, and prefer "
            f"a cheaper model for panel runs."
        )
    return None


@dataclass
class Completion:
    """One model response, normalized across providers."""
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class ProviderError(RuntimeError):
    """A provider call failed in a way retries did not fix."""


class BudgetExceeded(RuntimeError):
    """The run hit its configured call or token ceiling and stopped."""


class Provider(Protocol):
    """Minimal interface the runner depends on."""

    name: str
    model: str

    def complete(self, system: str, user: str, max_tokens: int = 256) -> Completion:
        ...


# ──────────────────────────────────────────────────────────────────────
# Budget
# ──────────────────────────────────────────────────────────────────────

class BudgetGuard:
    """
    Hard ceiling on a run.

    Wraps a provider and counts every call. Once a limit is hit it raises
    instead of quietly truncating, because a panel that silently stopped at
    agent 180 of 500 produces a topline that looks fine and is wrong.
    """

    def __init__(
        self,
        provider: Provider,
        max_calls: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ):
        self.provider = provider
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    @property
    def name(self) -> str:
        return self.provider.name

    @property
    def model(self) -> str:
        return self.provider.model

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def check(self, planned_calls: int = 1) -> None:
        """Pre-flight check so a run fails before spending, not during."""
        if self.max_calls is not None and self.calls + planned_calls > self.max_calls:
            raise BudgetExceeded(
                f"This run needs {planned_calls} more calls "
                f"({self.calls} already made) but the budget is "
                f"{self.max_calls}. Raise --max-calls or shrink the panel."
            )

    def complete(self, system: str, user: str, max_tokens: int = 256) -> Completion:
        self.check(1)
        if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
            raise BudgetExceeded(
                f"Token budget of {self.max_tokens} reached after "
                f"{self.calls} calls. Raise --max-tokens or shrink the panel."
            )

        result = self.provider.complete(system, user, max_tokens=max_tokens)
        self.calls += 1
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        return result


# ──────────────────────────────────────────────────────────────────────
# Mock
# ──────────────────────────────────────────────────────────────────────

class MockProvider:
    """
    Deterministic offline provider.

    Answers are a stable hash of the persona plus the question, which means
    the same agent gives the same answer every time, and different agents
    give different answers with demographic structure to them. That is enough
    to exercise sampling, parsing, weighting, and calibration end to end.

    It is not a model. Numbers from a mock run measure the pipeline, not any
    real system's accuracy, and the report labels them as such.
    """

    name = "mock"

    def __init__(self, model: str = "mock-v1", seed: int = 0, skew: float = 1.6):
        """
        Args:
            model: label recorded in the run metadata.
            seed: changes the mock's answers without changing anything else.
            skew: how lopsided mock opinions are. 1.0 is uniform across
                options; higher concentrates share on a few options, which is
                closer to how real survey answers distribute.
        """
        self.model = model
        self.seed = seed
        self.skew = max(1.0, skew)

    def _hash_float(self, *parts: str) -> float:
        payload = "\x1f".join(parts).encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:8], "big") / float(1 << 64)

    def complete(self, system: str, user: str, max_tokens: int = 256) -> Completion:
        options = _extract_options(user)
        if not options:
            return Completion(text="", input_tokens=0, output_tokens=0)

        # Weight each option by a stable hash of (persona, question, option).
        # The persona is in the system prompt, so agents with different
        # attributes get different weightings, which is what gives the mock
        # its subgroup structure.
        weights = [
            self._hash_float(str(self.seed), system, user, o) ** self.skew
            for o in options
        ]
        total = sum(weights) or 1.0

        pick = self._hash_float(str(self.seed), system, user, "__choice__") * total
        running = 0.0
        chosen = options[-1]
        for option, weight in zip(options, weights):
            running += weight
            if pick <= running:
                chosen = option
                break

        text = f"ANSWER: {chosen}"
        return Completion(
            text=text,
            input_tokens=len(system.split()) + len(user.split()),
            output_tokens=len(text.split()),
            latency_ms=0.0,
        )


def _extract_options(user_prompt: str) -> list[str]:
    """
    Pull the option list back out of a rendered prompt.

    The mock has no other channel to learn what it is allowed to answer, and
    keeping it to the prompt means the mock exercises the same prompt the real
    provider sees. See persona.render_question_prompt for the format.
    """
    options: list[str] = []
    in_block = False
    for line in user_prompt.splitlines():
        stripped = line.strip()
        if stripped == "OPTIONS:":
            in_block = True
            continue
        if in_block:
            if not stripped:
                break
            if stripped.startswith("- "):
                options.append(stripped[2:].strip())
            else:
                break
    return options


# ──────────────────────────────────────────────────────────────────────
# Anthropic
# ──────────────────────────────────────────────────────────────────────

class AnthropicProvider:
    """Real Anthropic Messages API calls over stdlib urllib."""

    name = "anthropic"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        timeout: int = 60,
        temperature: Optional[float] = None,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise ProviderError(
                "ANTHROPIC_API_KEY is not set. Set it, pass --api-key, or use "
                "--provider mock to run offline."
            )
        self.max_retries = max_retries
        self.timeout = timeout
        self.temperature = temperature

    def complete(self, system: str, user: str, max_tokens: int = 256) -> Completion:
        payload = json.dumps(build_payload(
            model=self.model,
            system=system,
            user=user,
            max_tokens=max_tokens,
            temperature=self.temperature,
        )).encode("utf-8")

        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    API_URL,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))

                latency = (time.time() - t0) * 1000
                blocks = data.get("content") or []
                text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
                usage = data.get("usage", {})
                return Completion(
                    text=text,
                    input_tokens=usage.get("input_tokens", 0),
                    output_tokens=usage.get("output_tokens", 0),
                    latency_ms=latency,
                )

            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                last_error = ProviderError(f"API error {e.code}: {body}")
                # 429 and 5xx are worth retrying; 4xx client errors are not.
                if e.code == 429 or e.code >= 500:
                    if attempt < self.max_retries - 1:
                        time.sleep(2 ** attempt)
                        continue
                raise last_error from e

            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise ProviderError(f"Provider call failed: {e}") from e

        raise ProviderError(f"Provider call failed after {self.max_retries} attempts: {last_error}")


# ──────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────

def build_provider(
    name: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    seed: int = 0,
    temperature: Optional[float] = None,
) -> Provider:
    if name == "mock":
        return MockProvider(model=model or "mock-v1", seed=seed)
    if name == "anthropic":
        return AnthropicProvider(
            model=model or DEFAULT_MODEL,
            api_key=api_key,
            temperature=temperature,
        )
    raise ProviderError(f"Unknown provider '{name}'. Valid: mock, anthropic")
