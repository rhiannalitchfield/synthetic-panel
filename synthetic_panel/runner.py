"""
PanelRunner: sample a panel, poll it, collect the answers.

The loop is agent-major rather than question-major so that one agent answers
the whole survey before the next one starts. That keeps a partial run
interpretable: 200 complete respondents is a usable panel, 400 respondents
who each answered half the survey is not.
"""

from __future__ import annotations

import time
import uuid
from typing import Callable, Optional

from .cache import ResponseCache
from .models import (
    Agent, AgentResponse, PanelRun, ParseStatus, PopulationSpec, Question,
    Survey, response_cache_key,
)
from .parse import parse_choice
from .persona import render_persona, render_question_prompt
from .provider import BudgetGuard, Provider
from .sampling import sample_agents


ProgressFn = Callable[[int, int, AgentResponse], None]


class PanelRunner:
    """
    Runs a survey against a synthetic panel.

    Usage:
        runner = PanelRunner(provider=build_provider("mock"))
        run = runner.run(population, survey, n=200)
    """

    def __init__(
        self,
        provider: Provider,
        cache_path: Optional[str] = None,
        use_cache: bool = True,
        max_tokens: int = 256,
        max_calls: Optional[int] = None,
        max_total_tokens: Optional[int] = None,
        call_delay_s: float = 0.0,
        continue_on_error: bool = True,
        verbose: bool = False,
        on_progress: Optional[ProgressFn] = None,
    ):
        """
        Args:
            provider: model backend. Wrapped in a BudgetGuard internally.
            cache_path: JSONL file for response reuse. None disables caching.
            use_cache: read prior responses. False re-asks everything but
                still writes, which is how you refresh a stale run.
            max_tokens: per-response output ceiling. Answers are one line.
            max_calls: hard ceiling on provider calls for the whole run.
            max_total_tokens: hard ceiling on tokens for the whole run.
            call_delay_s: pause between live calls, for rate limits.
            continue_on_error: record failed calls and keep going rather than
                losing the run to one bad response.
            on_progress: called after every response as (done, total, response).
        """
        self.guard = BudgetGuard(
            provider, max_calls=max_calls, max_tokens=max_total_tokens
        )
        self.cache_path = cache_path
        self.use_cache = use_cache
        self.max_tokens = max_tokens
        self.call_delay_s = call_delay_s
        self.continue_on_error = continue_on_error
        self.verbose = verbose
        self.on_progress = on_progress

    # ── main entry point ───────────────────────────────────────────────
    def run(
        self,
        population: PopulationSpec,
        survey: Survey,
        n: int,
        seed: int = 42,
        method: str = "stratified",
        agents: Optional[list[Agent]] = None,
    ) -> PanelRun:
        """
        Sample `n` agents and ask each of them every question in the survey.

        Pass `agents` to reuse an existing panel, which is how you compare two
        models on identical respondents.
        """
        if agents is None:
            agents = sample_agents(population, n=n, seed=seed, method=method)

        total = len(agents) * len(survey.questions)

        # Fail before spending rather than partway through.
        if self.guard.max_calls is not None:
            self.guard.check(total)

        run = PanelRun(
            run_id=str(uuid.uuid4())[:8],
            population=population,
            survey=survey,
            agents=agents,
            responses=[],
            model=self.guard.model,
            provider=self.guard.name,
            seed=seed,
        )

        cache = ResponseCache(self.cache_path, enabled=bool(self.cache_path))
        done = 0

        try:
            for agent in agents:
                system = render_persona(agent, population)

                for question in survey.questions:
                    response = self._ask(agent, question, system, cache)
                    run.responses.append(response)
                    done += 1

                    if self.on_progress:
                        self.on_progress(done, total, response)
                    if self.verbose and done % 25 == 0:
                        print(
                            f"  {done}/{total} responses "
                            f"({cache_pct(run)}% cached, "
                            f"{self.guard.calls} live calls)"
                        )
        finally:
            cache.close()

        return run

    # ── one agent, one question ────────────────────────────────────────
    def _ask(
        self,
        agent: Agent,
        question: Question,
        system: str,
        cache: ResponseCache,
    ) -> AgentResponse:
        key = response_cache_key(agent, question, self.guard.model, system)

        if self.use_cache:
            hit = cache.get(key)
            if hit is not None:
                return hit

        user = render_question_prompt(question)

        try:
            completion = self.guard.complete(system, user, max_tokens=self.max_tokens)
        except Exception as e:
            if not self.continue_on_error or _is_fatal(e):
                raise
            response = AgentResponse(
                agent_id=agent.id,
                question_id=question.id,
                raw_response="",
                choice=None,
                parse_status=ParseStatus.ERROR,
                error=str(e),
            )
            # Errors are deliberately not cached. A 500 is not an answer, and
            # caching it would make the failure permanent across re-runs.
            return response

        choice, status = parse_choice(completion.text, question)

        response = AgentResponse(
            agent_id=agent.id,
            question_id=question.id,
            raw_response=completion.text,
            choice=choice,
            parse_status=status,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            latency_ms=completion.latency_ms,
            cached=False,
        )
        cache.put(key, response)

        if self.call_delay_s > 0:
            time.sleep(self.call_delay_s)

        return response

    # ── reporting ──────────────────────────────────────────────────────
    @property
    def live_calls(self) -> int:
        return self.guard.calls

    @property
    def tokens_used(self) -> int:
        return self.guard.total_tokens


def _is_fatal(e: Exception) -> bool:
    """Budget errors always stop the run; transport errors do not have to."""
    from .provider import BudgetExceeded
    return isinstance(e, (BudgetExceeded, KeyboardInterrupt))


def cache_pct(run: PanelRun) -> int:
    return int(round(run.cache_hit_rate * 100))
