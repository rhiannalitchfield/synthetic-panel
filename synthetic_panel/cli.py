"""
Command line interface.

    synthetic-panel validate  --population P --survey S [--truth T]
    synthetic-panel sample    --population P -n 200
    synthetic-panel run       --population P --survey S [--truth T] -n 200

`validate` and `sample` never touch a provider, so you can get the specs and
the panel composition right before spending anything.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

from .calibrate import calibrate
from .export import write_all
from .models import AgentResponse
from .provider import (
    BudgetExceeded, ProviderError, build_provider, thinking_warning,
)
from .report import render_text_summary, write_html_report
from .sampling import SamplingError, measure_fidelity, sample_agents, thin_cells
from .spec import (
    SpecError, check_alignment, load_ground_truth, load_population, load_survey,
)


def _fail(message: str) -> int:
    print(f"\nError: {message}\n", file=sys.stderr)
    return 1


def _load_specs(args) -> tuple:
    population = load_population(args.population)
    survey = load_survey(args.survey) if getattr(args, "survey", None) else None
    truth = load_ground_truth(args.truth) if getattr(args, "truth", None) else None
    return population, survey, truth


# ──────────────────────────────────────────────────────────────────────
# validate
# ──────────────────────────────────────────────────────────────────────

def cmd_validate(args) -> int:
    population, survey, truth = _load_specs(args)

    print(f"\nPopulation : {population.name}")
    print(f"  {len(population.attributes)} attributes, "
          f"{population.cell_count:,} distinct cells")
    for a in population.attributes:
        levels = ", ".join(f"{lv.value} {lv.share:.0%}" for lv in a.levels)
        print(f"    {a.name}: {levels}")
    if population.joint:
        print(f"  {len(population.joint)} joint constraint(s)")

    if survey is not None:
        print(f"\nSurvey     : {survey.name}")
        print(f"  {len(survey.questions)} questions")
        for q in survey.questions:
            print(f"    [{q.id}] {q.text[:64]}"
                  f"{'...' if len(q.text) > 64 else ''} "
                  f"({len(q.options)} options)")

    if truth is not None:
        toplines = sum(1 for c in truth.cells if c.is_topline)
        print(f"\nGround truth: {truth.name}")
        print(f"  {toplines} topline(s), {len(truth.cells) - toplines} subgroup cell(s)")
        if truth.source:
            print(f"  Source: {truth.source}")

    warnings = check_alignment(population, survey, truth) if survey else []
    if warnings:
        print(f"\n{len(warnings)} warning(s):")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("\nAll specs valid and aligned.")

    print()
    return 0


# ──────────────────────────────────────────────────────────────────────
# sample
# ──────────────────────────────────────────────────────────────────────

def cmd_sample(args) -> int:
    population = load_population(args.population)
    agents = sample_agents(
        population, n=args.n, seed=args.seed, method=args.method
    )

    print(f"\nSampled {len(agents):,} agents from {population.name} "
          f"({args.method}, seed {args.seed})\n")

    for f in measure_fidelity(agents, population):
        print(f"  {f.attribute}")
        for level in f.target:
            target = f.target[level]
            actual = f.actual.get(level, 0.0)
            drift = actual - target
            flag = "  <-- drift" if abs(drift) > 0.02 else ""
            print(f"    {level:<24} target {target:6.1%}   "
                  f"panel {actual:6.1%}   {drift:+.1%}{flag}")
        print()

    if args.dimensions:
        dims = [d.strip() for d in args.dimensions.split(",") if d.strip()]
        thin = thin_cells(agents, dims, minimum=args.min_cell)
        if thin:
            print(f"  Cells under {args.min_cell} agents on "
                  f"[{', '.join(dims)}]:")
            for key, count in thin[:15]:
                label = ", ".join(f"{d}={v}" for d, v in zip(dims, key))
                print(f"    {count:>4}  {label}")
            if len(thin) > 15:
                print(f"    ... and {len(thin) - 15} more")
            print("\n  Subgroup estimates from these cells will be noise.\n")
        else:
            print(f"  All cells on [{', '.join(dims)}] have at least "
                  f"{args.min_cell} agents.\n")

    if args.show:
        print(f"  First {min(args.show, len(agents))} agents:")
        for agent in agents[:args.show]:
            attrs = ", ".join(f"{k}={v}" for k, v in agent.attributes.items())
            print(f"    {agent.id}  {attrs}")
        print()

    return 0


# ──────────────────────────────────────────────────────────────────────
# run
# ──────────────────────────────────────────────────────────────────────

def cmd_run(args) -> int:
    population, survey, truth = _load_specs(args)
    if survey is None:
        return _fail("--survey is required for `run`.")

    for warning in check_alignment(population, survey, truth):
        print(f"  warning: {warning}")

    total_calls = args.n * len(survey.questions)
    print(f"\n{args.n:,} agents x {len(survey.questions)} questions "
          f"= {total_calls:,} responses")

    if args.dry_run:
        print(f"\nDry run. Nothing was sent.")
        print(f"  Provider     : {args.provider}")
        print(f"  Max calls    : {total_calls:,} (before cache reuse)")
        print(f"  Output cap   : {args.max_tokens} tokens per response")
        if args.cache and os.path.exists(args.cache):
            from .cache import ResponseCache
            cached = ResponseCache(args.cache)
            print(f"  Cache        : {len(cached):,} prior responses at "
                  f"{args.cache}")
        print()
        return 0

    if args.provider == "anthropic":
        warning = thinking_warning(args.model or "")
        if warning:
            print(f"\n  warning: {warning}")

    if args.provider == "anthropic" and not args.yes:
        print(f"\nAbout to make up to {total_calls:,} live API calls "
              f"to {args.model or 'the default model'}.")
        answer = input("Continue? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("Cancelled.")
            return 0

    try:
        provider = build_provider(
            args.provider,
            model=args.model,
            api_key=args.api_key,
            seed=args.seed,
            temperature=args.temperature,
        )
    except ProviderError as e:
        return _fail(str(e))

    from .runner import PanelRunner

    def progress(done: int, total: int, response: AgentResponse) -> None:
        if done % max(1, total // 40) == 0 or done == total:
            pct = done / total * 100
            print(f"\r  {done:,}/{total:,} ({pct:.0f}%)", end="", flush=True)

    runner = PanelRunner(
        provider=provider,
        cache_path=args.cache,
        use_cache=not args.no_cache,
        max_tokens=args.max_tokens,
        max_calls=args.max_calls,
        max_total_tokens=args.max_total_tokens,
        call_delay_s=args.delay,
        on_progress=None if args.quiet else progress,
    )

    try:
        run = runner.run(
            population, survey, n=args.n, seed=args.seed, method=args.method
        )
    except BudgetExceeded as e:
        return _fail(str(e))
    except KeyboardInterrupt:
        print("\n\nInterrupted. Responses already fetched are in the cache; "
              "re-run the same command to resume.")
        return 130

    if not args.quiet:
        print()

    report = None
    if truth is not None:
        report = calibrate(
            run,
            truth,
            weighted=not args.no_weighting,
            rake_attributes=(
                [a.strip() for a in args.rake_on.split(",") if a.strip()]
                if args.rake_on else None
            ),
            min_cell_agents=args.min_cell,
        )

    print(render_text_summary(run, report))

    out_dir = args.out
    stem = args.name or f"panel_{run.run_id}"
    paths = write_all(run, report, out_dir, stem=stem)
    html_path = write_html_report(
        run, os.path.join(out_dir, f"{stem}_report.html"), report
    )
    paths["html"] = html_path

    print("\n  Written:")
    for kind, path in paths.items():
        print(f"    {kind:<18} {path}")
    print()

    return 0


# ──────────────────────────────────────────────────────────────────────
# Parser
# ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="synthetic-panel",
        description="Build synthetic survey panels and calibrate them against "
                    "real results.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # validate
    p_val = subparsers.add_parser(
        "validate", help="Check spec files and report mismatches. No API calls."
    )
    p_val.add_argument("--population", required=True)
    p_val.add_argument("--survey")
    p_val.add_argument("--truth")
    p_val.set_defaults(func=cmd_validate)

    # sample
    p_sam = subparsers.add_parser(
        "sample", help="Draw a panel and inspect its composition. No API calls."
    )
    p_sam.add_argument("--population", required=True)
    p_sam.add_argument("-n", type=int, default=200, help="panel size")
    p_sam.add_argument("--seed", type=int, default=42)
    p_sam.add_argument("--method", default="stratified",
                       choices=["stratified", "random"])
    p_sam.add_argument("--dimensions",
                       help="comma-separated attributes to check cell sizes on")
    p_sam.add_argument("--min-cell", type=int, default=20)
    p_sam.add_argument("--show", type=int, default=0,
                       help="print this many sampled agents")
    p_sam.set_defaults(func=cmd_sample)

    # run
    p_run = subparsers.add_parser(
        "run", help="Poll a synthetic panel and score it against ground truth."
    )
    p_run.add_argument("--population", required=True)
    p_run.add_argument("--survey", required=True)
    p_run.add_argument("--truth", help="ground truth to calibrate against")
    p_run.add_argument("-n", type=int, default=200, help="panel size")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--method", default="stratified",
                       choices=["stratified", "random"])

    p_run.add_argument("--provider", default="mock", choices=["mock", "anthropic"])
    p_run.add_argument("--model", help="model id, provider-specific")
    p_run.add_argument("--api-key", help="overrides ANTHROPIC_API_KEY")
    p_run.add_argument("--temperature", type=float, default=None,
                       help="omitted by default; ignored on models that "
                            "reject sampling parameters")
    p_run.add_argument("--max-tokens", type=int, default=256,
                       help="output cap per response")
    p_run.add_argument("--delay", type=float, default=0.0,
                       help="seconds between live calls")

    p_run.add_argument("--cache", default=None,
                       help="JSONL response cache; enables resume")
    p_run.add_argument("--no-cache", action="store_true",
                       help="re-ask everything, still writes to the cache")
    p_run.add_argument("--max-calls", type=int,
                       help="hard ceiling on provider calls")
    p_run.add_argument("--max-total-tokens", type=int,
                       help="hard ceiling on tokens")

    p_run.add_argument("--no-weighting", action="store_true",
                       help="skip post-stratification")
    p_run.add_argument("--rake-on",
                       help="comma-separated attributes to rake on")
    p_run.add_argument("--min-cell", type=int, default=20,
                       help="flag subgroup cells below this many agents")

    p_run.add_argument("--out", default="runs", help="output directory")
    p_run.add_argument("--name", help="output filename stem")
    p_run.add_argument("--dry-run", action="store_true",
                       help="print the plan and exit without calling anything")
    p_run.add_argument("-y", "--yes", action="store_true",
                       help="skip the confirmation prompt for live runs")
    p_run.add_argument("-q", "--quiet", action="store_true")
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (SpecError, SamplingError) as e:
        return _fail(str(e))
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
