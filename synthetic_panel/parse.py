"""
Turning a model's text back into a survey option.

Parsing is tiered, and which tier fired is recorded on every response:

    OK          — the model followed the ANSWER: format and named an option
    RECOVERED   — the answer was identifiable by looser matching
    UNPARSEABLE — no single option could be identified

The distinction matters. A run where 30% of answers needed recovery is a run
whose topline depends on the parser's judgment as much as the model's, and
the report shows that rate rather than burying it.

Ambiguity always loses. If a response could plausibly be two options, it is
unparseable, not a coin flip.
"""

from __future__ import annotations

import re
import string
from typing import Optional

from .models import ParseStatus, Question


ANSWER_RE = re.compile(r"ANSWER\s*[:\-]\s*(.+)", re.IGNORECASE)
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    return " ".join(text.lower().translate(_PUNCT).split())


def _exact(candidate: str, question: Question) -> Optional[str]:
    target = normalize(candidate)
    if not target:
        return None
    for option in question.options:
        if normalize(option) == target:
            return option
    return None


def _by_label(candidate: str, question: Question) -> Optional[str]:
    """
    Match a bare positional label: "A", "b)", "2.", "option 3".

    Only applies when the label is the whole answer, so a response of "3" maps
    to the third option but "I'd say 3 out of 10" does not.
    """
    text = normalize(candidate)
    text = re.sub(r"^option\s+", "", text)
    if not text:
        return None

    if len(text) == 1 and text.isalpha():
        index = ord(text) - ord("a")
        if 0 <= index < len(question.options):
            return question.options[index]

    if text.isdigit():
        index = int(text) - 1
        if 0 <= index < len(question.options):
            return question.options[index]

    return None


def _contains_phrase(haystack: str, needle: str) -> bool:
    """
    Whole-word containment.

    Plain substring matching is wrong here in a way that quietly corrupts
    results: "agree" is a substring of "disagree", and "no" is a substring of
    "not". A response of "I'm not comfortable answering" would match the "No"
    option and be counted as a real answer. Word boundaries are the difference
    between an unparseable refusal and a fabricated data point.
    """
    if not needle:
        return False
    return re.search(rf"\b{re.escape(needle)}\b", haystack) is not None


def _unique_containment(candidate: str, question: Question) -> Optional[str]:
    """
    Find the one option named in the response, if exactly one is.

    Options can legitimately nest: "Agree" sits inside "Strongly agree", so a
    response naming the longer one matches both. When the matches nest, the
    longest wins, since that is the more specific claim. When they do not
    nest, the response named two different options and nothing is returned.
    """
    text = normalize(candidate)
    if not text:
        return None

    matches = [o for o in question.options if _contains_phrase(text, normalize(o))]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]

    longest = max(matches, key=lambda o: len(normalize(o)))
    others = [o for o in matches if o is not longest]
    if all(_contains_phrase(normalize(longest), normalize(o)) for o in others):
        return longest
    return None


def parse_choice(
    raw_response: str,
    question: Question,
) -> tuple[Optional[str], ParseStatus]:
    """
    Extract the chosen option from a model response.

    Returns (option, status). Option is None when status is UNPARSEABLE.
    """
    if not raw_response or not raw_response.strip():
        return None, ParseStatus.UNPARSEABLE

    text = raw_response.strip()

    # Tier 1: the requested format, answered cleanly.
    match = ANSWER_RE.search(text)
    if match:
        candidate = match.group(1).strip().splitlines()[0].strip()
        hit = _exact(candidate, question)
        if hit is not None:
            return hit, ParseStatus.OK

        # Right format, loose content. Still worth recovering, but flagged.
        for finder in (_by_label, _unique_containment):
            hit = finder(candidate, question)
            if hit is not None:
                return hit, ParseStatus.RECOVERED

    # Tier 2: no ANSWER: prefix, but the whole response is an option.
    hit = _exact(text, question)
    if hit is not None:
        return hit, ParseStatus.OK

    # Tier 3: looser matching over the full response.
    for finder in (_by_label, _unique_containment):
        hit = finder(text, question)
        if hit is not None:
            return hit, ParseStatus.RECOVERED

    # Last try: the first line alone, for responses that answer and then ramble.
    first_line = text.splitlines()[0].strip()
    if first_line and first_line != text:
        hit = _exact(first_line, question)
        if hit is not None:
            return hit, ParseStatus.RECOVERED
        hit = _unique_containment(first_line, question)
        if hit is not None:
            return hit, ParseStatus.RECOVERED

    return None, ParseStatus.UNPARSEABLE
