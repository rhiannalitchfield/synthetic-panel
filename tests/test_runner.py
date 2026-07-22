"""Provider, cache, and the end-to-end run loop."""

import json
import os

import pytest

from synthetic_panel.cache import ResponseCache
from synthetic_panel.calibrate import calibrate
from synthetic_panel.models import (
    Agent, AgentResponse, ParseStatus, Question, response_cache_key,
)
from synthetic_panel.persona import render_persona, render_question_prompt
from synthetic_panel.provider import (
    BudgetExceeded, BudgetGuard, MockProvider, ProviderError, build_provider,
)
from synthetic_panel.report import render_html, render_text_summary
from synthetic_panel.runner import PanelRunner
from synthetic_panel.spec import (
    load_ground_truth, load_population, load_survey, parse_population, parse_survey,
)


HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(HERE), "examples")

POP = parse_population({
    "name": "test pop",
    "attributes": {
        "gender": {"woman": 0.5, "man": 0.5},
        "age": {"young": 0.5, "old": 0.5},
    },
})
SURVEY = parse_survey({
    "name": "test survey",
    "questions": [
        {"id": "q1", "text": "Yes or no?", "options": ["Yes", "No"]},
        {"id": "q2", "text": "Pick one.", "options": ["A", "B", "C"]},
    ],
})


# ── persona and prompt ─────────────────────────────────────────────────

def test_persona_includes_attributes():
    agent = Agent(id="a0", attributes={"gender": "woman", "age": "young"})
    system = render_persona(agent, POP)
    assert "gender: woman" in system
    assert "age: young" in system


def test_persona_uses_labels_and_descriptions():
    pop = parse_population({"attributes": {
        "income": {"label": "Household income", "levels": {
            "low": {"share": 1.0, "description": "tight budget"},
        }},
    }})
    agent = Agent(id="a0", attributes={"income": "low"})
    system = render_persona(agent, pop)
    assert "Household income: low (tight budget)" in system


def test_custom_persona_template():
    pop = parse_population({
        "attributes": {"age": {"young": 1.0}},
        "persona_template": "You are a {age} person. ANSWER: format.",
    })
    agent = Agent(id="a0", attributes={"age": "young"})
    assert render_persona(agent, pop) == "You are a young person. ANSWER: format."


def test_persona_template_with_unknown_field_errors_clearly():
    pop = parse_population({
        "attributes": {"age": {"young": 1.0}},
        "persona_template": "You are {height} tall.",
    })
    with pytest.raises(ValueError, match="unknown field"):
        render_persona(Agent(id="a0", attributes={"age": "young"}), pop)


def test_question_prompt_has_parseable_options_block():
    q = Question(id="q", text="Pick.", options=["Alpha", "Beta"])
    prompt = render_question_prompt(q)
    assert "OPTIONS:\n- Alpha\n- Beta" in prompt


# ── mock provider ──────────────────────────────────────────────────────

def test_mock_provider_is_deterministic():
    p = MockProvider(seed=1)
    a = p.complete("system", render_question_prompt(
        Question(id="q", text="t", options=["Yes", "No"])))
    b = p.complete("system", render_question_prompt(
        Question(id="q", text="t", options=["Yes", "No"])))
    assert a.text == b.text


def test_mock_provider_only_returns_valid_options():
    q = Question(id="q", text="t", options=["Yes", "No", "Maybe"])
    prompt = render_question_prompt(q)
    p = MockProvider(seed=3)
    for i in range(50):
        text = p.complete(f"persona {i}", prompt).text
        assert text.replace("ANSWER: ", "") in q.options


def test_mock_provider_varies_by_persona():
    q = Question(id="q", text="t", options=["Yes", "No"])
    prompt = render_question_prompt(q)
    p = MockProvider(seed=1)
    answers = {p.complete(f"persona {i}", prompt).text for i in range(30)}
    assert len(answers) > 1


def test_build_provider_rejects_unknown_name():
    with pytest.raises(ProviderError, match="Unknown provider"):
        build_provider("gpt")


# ── budget guard ───────────────────────────────────────────────────────

def test_budget_guard_counts_calls():
    guard = BudgetGuard(MockProvider(), max_calls=10)
    prompt = render_question_prompt(Question(id="q", text="t", options=["a", "b"]))
    guard.complete("s", prompt)
    assert guard.calls == 1


def test_budget_guard_blocks_over_limit():
    guard = BudgetGuard(MockProvider(), max_calls=2)
    prompt = render_question_prompt(Question(id="q", text="t", options=["a", "b"]))
    guard.complete("s", prompt)
    guard.complete("s", prompt)
    with pytest.raises(BudgetExceeded, match="budget is 2"):
        guard.complete("s", prompt)


def test_budget_preflight_fails_before_spending():
    guard = BudgetGuard(MockProvider(), max_calls=5)
    with pytest.raises(BudgetExceeded, match="needs 100 more calls"):
        guard.check(100)
    assert guard.calls == 0


def test_runner_refuses_a_run_it_cannot_afford():
    runner = PanelRunner(provider=MockProvider(), max_calls=5)
    with pytest.raises(BudgetExceeded):
        runner.run(POP, SURVEY, n=100)


# ── cache ──────────────────────────────────────────────────────────────

def test_cache_roundtrip(tmp_path):
    path = str(tmp_path / "c.jsonl")
    response = AgentResponse(
        agent_id="a0", question_id="q1", raw_response="ANSWER: Yes",
        choice="Yes", input_tokens=5, output_tokens=3,
    )
    with ResponseCache(path) as cache:
        cache.put("k1", response)

    reloaded = ResponseCache(path)
    hit = reloaded.get("k1")
    assert hit.choice == "Yes"
    assert hit.cached is True
    assert hit.input_tokens == 5
    assert reloaded.get("missing") is None


def test_cache_skips_corrupt_lines(tmp_path):
    path = str(tmp_path / "c.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"key": "good", "agent_id": "a", "question_id": "q",
                            "choice": "Yes", "parse_status": "ok",
                            "raw_response": ""}) + "\n")
        f.write("{ this is not json\n")
        f.write("\n")

    cache = ResponseCache(path)
    assert cache.get("good") is not None
    assert cache.corrupt_lines == 1


def test_cache_key_changes_with_persona():
    agent = Agent(id="a0", attributes={"age": "young"})
    q = Question(id="q1", text="t", options=["a", "b"])
    k1 = response_cache_key(agent, q, "m", "persona one")
    k2 = response_cache_key(agent, q, "m", "persona two")
    assert k1 != k2


def test_cache_key_changes_with_model_and_attributes():
    q = Question(id="q1", text="t", options=["a", "b"])
    base = response_cache_key(Agent("a0", {"age": "young"}), q, "m1", "p")
    assert base != response_cache_key(Agent("a0", {"age": "old"}), q, "m1", "p")
    assert base != response_cache_key(Agent("a0", {"age": "young"}), q, "m2", "p")


def test_identical_personas_do_not_share_a_cached_answer():
    # Two agents with the same attributes are still two respondents. Sharing
    # one answer between them would report zero within-cell variance as a
    # finding about the population.
    q = Question(id="q1", text="t", options=["a", "b"])
    a = response_cache_key(Agent("a0", {"age": "young"}), q, "m1", "p")
    b = response_cache_key(Agent("a9", {"age": "young"}), q, "m1", "p")
    assert a != b


# ── run loop ───────────────────────────────────────────────────────────

def test_run_produces_one_response_per_agent_question():
    runner = PanelRunner(provider=MockProvider())
    run = runner.run(POP, SURVEY, n=20)
    assert len(run.agents) == 20
    assert len(run.responses) == 40
    assert run.parse_failure_rate == 0.0


def test_run_is_reproducible():
    a = PanelRunner(provider=MockProvider(seed=1)).run(POP, SURVEY, n=15, seed=9)
    b = PanelRunner(provider=MockProvider(seed=1)).run(POP, SURVEY, n=15, seed=9)
    assert [r.choice for r in a.responses] == [r.choice for r in b.responses]


def test_second_run_is_served_from_cache(tmp_path):
    path = str(tmp_path / "c.jsonl")

    first = PanelRunner(provider=MockProvider(), cache_path=path)
    run1 = first.run(POP, SURVEY, n=10)
    assert first.live_calls == 20
    assert run1.cache_hit_rate == 0.0

    second = PanelRunner(provider=MockProvider(), cache_path=path)
    run2 = second.run(POP, SURVEY, n=10)
    assert second.live_calls == 0
    assert run2.cache_hit_rate == 1.0
    assert [r.choice for r in run1.responses] == [r.choice for r in run2.responses]


def test_no_cache_flag_re_asks_everything(tmp_path):
    path = str(tmp_path / "c.jsonl")
    PanelRunner(provider=MockProvider(), cache_path=path).run(POP, SURVEY, n=5)

    second = PanelRunner(provider=MockProvider(), cache_path=path, use_cache=False)
    second.run(POP, SURVEY, n=5)
    assert second.live_calls == 10


def test_cached_response_is_attributed_to_the_current_agent(tmp_path):
    path = str(tmp_path / "c.jsonl")
    PanelRunner(provider=MockProvider(), cache_path=path).run(POP, SURVEY, n=10)
    run = PanelRunner(provider=MockProvider(), cache_path=path).run(POP, SURVEY, n=10)

    agent_ids = {a.id for a in run.agents}
    assert all(r.agent_id in agent_ids for r in run.responses)
    assert {r.question_id for r in run.responses} == {"q1", "q2"}


def test_provider_errors_are_recorded_not_fatal():
    class Broken:
        name, model = "broken", "broken"

        def complete(self, system, user, max_tokens=256):
            raise RuntimeError("upstream exploded")

    run = PanelRunner(provider=Broken(), continue_on_error=True).run(POP, SURVEY, n=3)
    assert len(run.responses) == 6
    assert all(r.parse_status == ParseStatus.ERROR for r in run.responses)
    assert run.parse_failure_rate == 1.0


def test_provider_errors_are_not_cached(tmp_path):
    path = str(tmp_path / "c.jsonl")

    class Broken:
        name, model = "broken", "broken"

        def complete(self, system, user, max_tokens=256):
            raise RuntimeError("upstream exploded")

    PanelRunner(provider=Broken(), cache_path=path).run(POP, SURVEY, n=3)
    assert len(ResponseCache(path)) == 0


def test_reusing_an_agent_list_keeps_the_panel_identical():
    from synthetic_panel.sampling import sample_agents
    agents = sample_agents(POP, n=12, seed=4)
    run = PanelRunner(provider=MockProvider()).run(POP, SURVEY, n=0, agents=agents)
    assert [a.id for a in run.agents] == [a.id for a in agents]


# ── end to end on the shipped examples ─────────────────────────────────

def test_examples_run_end_to_end(tmp_path):
    population = load_population(
        os.path.join(EXAMPLES, "populations", "us_adults.yaml"))
    survey = load_survey(
        os.path.join(EXAMPLES, "surveys", "household_finances.yaml"))
    truth = load_ground_truth(
        os.path.join(EXAMPLES, "ground_truth", "household_finances_truth.yaml"))

    run = PanelRunner(provider=MockProvider(seed=1)).run(
        population, survey, n=120, seed=42
    )
    assert len(run.responses) == 120 * 5
    assert run.parse_failure_rate == 0.0

    report = calibrate(run, truth, weighted=True)
    assert report.toplines
    assert report.subgroup_comparisons
    assert 0.0 <= report.topline_mae <= 1.0
    assert report.unweighted_topline_mae is not None

    html = render_html(run, report)
    assert "<!DOCTYPE html>" in html
    assert "Household Finances Pulse" in html
    assert "Mock run" in html            # mock provenance is disclosed

    text = render_text_summary(run, report)
    assert "Topline MAE" in text
