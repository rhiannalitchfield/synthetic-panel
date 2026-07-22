"""
Per-model request rules.

These are the cheapest tests in the suite and the most valuable, because
both failure modes they cover are invisible until a live run: one returns a
400 partway through a paid batch, and the other returns 200 and quietly
multiplies the bill.
"""

import pytest

from synthetic_panel.provider import build_payload, thinking_warning


SYSTEM = "You are answering a survey as one specific person."
USER = "Yes or no?\n\nOPTIONS:\n- Yes\n- No"


def payload(model, **kwargs):
    return build_payload(model=model, system=SYSTEM, user=USER, **kwargs)


# ── shape ──────────────────────────────────────────────────────────────

def test_payload_has_required_fields():
    p = payload("claude-haiku-4-5", max_tokens=128)
    assert p["model"] == "claude-haiku-4-5"
    assert p["max_tokens"] == 128
    assert p["system"] == SYSTEM
    assert p["messages"] == [{"role": "user", "content": USER}]


# ── sampling parameters ────────────────────────────────────────────────

def test_temperature_omitted_when_not_requested():
    assert "temperature" not in payload("claude-haiku-4-5")


def test_temperature_sent_to_models_that_accept_it():
    assert payload("claude-haiku-4-5", temperature=0.7)["temperature"] == 0.7
    assert payload("claude-sonnet-4-6", temperature=0.7)["temperature"] == 0.7


@pytest.mark.parametrize("model", [
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-sonnet-5",
    "claude-fable-5",
])
def test_temperature_dropped_for_models_that_reject_it(model):
    # These return a 400 if temperature is present, so it must never be sent
    # even when the caller explicitly asked for one.
    assert "temperature" not in payload(model, temperature=0.7)


def test_date_suffixed_model_ids_still_match():
    assert "temperature" not in payload(
        "claude-opus-4-8-20260101", temperature=0.7
    )


# ── thinking ───────────────────────────────────────────────────────────

def test_thinking_disabled_where_it_would_otherwise_run():
    # Sonnet 5 runs adaptive thinking when the field is omitted. On a
    # one-line survey answer that is pure waste, multiplied by every call.
    assert payload("claude-sonnet-5")["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize("model", [
    "claude-haiku-4-5",
    "claude-sonnet-4-6",
    "claude-opus-4-8",
    "claude-opus-4-7",
])
def test_thinking_field_omitted_where_it_is_already_off(model):
    # These do not think unless asked, so sending the field is noise.
    assert "thinking" not in payload(model)


@pytest.mark.parametrize("model", ["claude-fable-5", "claude-mythos-5"])
def test_thinking_never_sent_to_always_on_models(model):
    # An explicit disable returns a 400 on these.
    assert "thinking" not in payload(model)


# ── warnings ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("model", ["claude-fable-5", "claude-mythos-5"])
def test_always_on_thinking_models_are_flagged(model):
    warning = thinking_warning(model)
    assert warning is not None
    assert "cannot disable thinking" in warning


@pytest.mark.parametrize("model", [
    "claude-haiku-4-5", "claude-sonnet-5", "claude-opus-4-8", "",
])
def test_no_warning_for_usable_models(model):
    assert thinking_warning(model) is None
