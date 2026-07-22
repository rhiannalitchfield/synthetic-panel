# synthetic-panel

Build a synthetic survey panel from a declarative population spec, ask it questions, then **find out how wrong it is** by comparing it against a survey somebody already ran for real.

Spawning a few hundred LLM personas and polling them is easy, and every answer that comes back looks plausible. That is the problem. A synthetic panel produces confident, well-formatted, demographically-labeled numbers whether or not it has any relationship to the population it claims to represent, and nothing about the output tells you which case you are in.

This tool is built around the part that tells you: point it at a question with a published answer, and it reports the gap.

```bash
pip install -e .

# Nothing below this line costs money or needs an API key.
python -m synthetic_panel.cli validate \
    --population examples/populations/us_adults.yaml \
    --survey examples/surveys/household_finances.yaml \
    --truth examples/ground_truth/household_finances_truth.yaml

python -m synthetic_panel.cli sample \
    --population examples/populations/us_adults.yaml -n 400

python -m synthetic_panel.cli run \
    --population examples/populations/us_adults.yaml \
    --survey examples/surveys/household_finances.yaml \
    --truth examples/ground_truth/household_finances_truth.yaml \
    -n 400 --provider mock --out runs
```

Run these from the repo root so the relative `examples/` paths resolve.

`pip install -e .` also installs a `synthetic-panel` console script, and every
command above works as `synthetic-panel validate ...` if you prefer. On many
systems, though, pip drops that script into a directory that is not on `PATH`
— pip warns about this at install time, and the result is a shell that reports
"command not found" for a package that installed perfectly well. The
`python -m` form has no such dependency, so it is what the rest of this README
uses.

That produces `runs/panel_<id>_report.html`: a single self-contained file with panel composition, per-question synthetic-vs-real comparisons, and a ranked list of the subgroups the panel got most wrong.

To run it against a real model, add `--provider anthropic` and set `ANTHROPIC_API_KEY`. A live run prompts for confirmation before spending anything; pass `-y` to skip the prompt in scripts.

---

## Three kinds of error, kept separate

A single accuracy score hides more than it shows, because a synthetic panel can be wrong in three unrelated ways with three different fixes.

**Sampling error.** The panel is 58% college-educated when the target population is 38%. This has nothing to do with the model. Reported as *panel composition* at the top of every report, before any accuracy figure, and correctable by weighting.

**Behavioral error.** The panel's college-educated respondents answer differently than real ones do. This is the only error that tells you whether the simulation works, and weighting cannot touch it.

**Aggregation error.** Unparseable answers get dropped, thin subgroup cells get treated as findings, extreme weights let one agent speak for thousands. Quiet, and usually the reason a number is confidently wrong.

The tool separates the first two by scoring every run twice, weighted and unweighted:

```
Topline MAE     : 6.4%
Unweighted MAE  : 9.1% (weighting moved it +2.7%)
```

Post-stratification removed 2.7 points, so that portion of the error was who was in the panel, not how they answered. The remaining 6.4% is the model's. If weighting makes things *worse*, the report says so explicitly, because that means the panel's composition error was cancelling out its behavioral error and the unweighted number was right for the wrong reason.

## Metrics

**MAE** — mean absolute error across a question's options. Comparable within a question.

**TVD** — total variation distance, half the L1 gap. Reads as *the share of respondents who would have to change their answer for the synthetic panel to match reality*. Comparable across questions with different option counts, which MAE is not.

The report color-codes MAE under 3% green, under 7% amber, above that red. Those thresholds are a readability convention, not a standard. What counts as acceptable depends entirely on the decision the number feeds.

## What the tool refuses to do quietly

Most of the design here is about failure modes that produce plausible output.

**Unparseable answers are excluded and counted, not guessed.** A model that replies "I'm not comfortable roleplaying a specific demographic" has not answered. Substring matching would find `No` inside `not` and record a real data point. The parser uses word boundaries and reports its own recovery rate, because a run where 30% of answers needed fuzzy matching is a run whose topline depends on the parser's judgment as much as the model's.

**Genuine ambiguity is unparseable, not a coin flip.** `"Could be Agree, could be Disagree"` returns nothing. Nested options resolve to the longest match, so `"I strongly agree"` correctly gives `Strongly agree` rather than `Agree`.

**Identical personas do not share a cached answer.** Two agents with the same attributes get the same prompt, so one call could serve both. That saving is refused: real respondents who share a demographic profile do not give identical answers, and reusing one answer across every matching agent would report zero within-cell variance as a fact about the population. Flattening a subgroup into a single voice is a failure mode worth detecting, so the cache must not manufacture it.

**Thin cells are flagged.** A subgroup estimate built on 3 agents is noise. The report labels it rather than printing it next to the ones built on 300.

**Weighting reports its own trustworthiness.** Raking a badly skewed panel either produces extreme weights (high design effect) or, with trimming on, quietly gives up and leaves the margins unmatched. Both are caught: `is_trustworthy` checks the design effect *and* the residual margin error, because checking only the first would let trimming launder an unusable panel into a stable-looking one.

**Budgets fail before spending, not during.** 500 agents times 8 questions is 4,000 calls, and the gap between that and an accidental 40,000 is one mistyped flag. `--max-calls` is checked up front, and a run that would exceed it refuses to start rather than stopping at agent 180 and producing a topline that looks fine.

## Population specs

```yaml
name: US adults
attributes:
  age_band:
    levels: { "18-29": 0.21, "30-44": 0.25, "45-64": 0.32, "65+": 0.22 }
  income:
    label: Household income
    levels:
      under $50k:
        share: 0.38
        description: often has little slack in the monthly budget
      over $100k: { share: 0.62 }

# Without this, 65-year-olds hold postgraduate degrees at the same rate as
# 30-year-olds.
joint:
  - when: { age_band: "65+" }
    attribute: income
    shares: { under $50k: 0.46, over $100k: 0.54 }
```

Shares may be written as proportions or percentages, and are normalized. A distribution that does not sum to 1 within tolerance is rejected with the file and key that caused it.

**Conditional distributions must reconcile with the marginals above them.** If you condition income on age for only some age bands, the rest fall back to the marginal and the panel's overall income split drifts. `sample` flags the drift, but it is your spec's fault, not the sampler's. Weighting to a marginal your own joint block contradicts is worse than not weighting at all. The shipped example specifies every age band and documents how to check the arithmetic.

Sampling is `stratified` by default: agents are allocated by largest remainder, so a 400-agent panel with a 51/49 gender split gets exactly 204/196 rather than roughly half plus luck. Use `--method random` for independent draws when you want to study how much of a panel's error is composition.

Both are deterministic given `--seed`.

## Getting real ground truth

The shipped `examples/ground_truth/` file is **fabricated**. Every number in it was invented to give the demo something to compare against, and it says so in a comment block at the top. Do not cite it.

For real calibration, use a survey that published crosstabs:

- **Pew Research Center** — topline and demographic breaks, free
- **ANES** (American National Election Studies) — full microdata
- **GSS** (General Social Survey), NORC
- **Federal Reserve SHED** — household economics, where the $400 emergency expense question comes from
- **Eurobarometer** — EU populations

Two rules when you swap real data in. Option labels must match your survey file exactly, and subgroup keys must match your population spec's attribute names and level values. `validate` reports both kinds of mismatch as warnings rather than silently scoring them as zero.

Copy the real survey's question wording exactly, including its "don't know" and "prefer not to say" options. A synthetic panel asked a cleaner version of the question will not match a real panel asked the messy one, and you will misattribute that gap to the model.

## Library use

```python
from synthetic_panel import (
    load_population, load_survey, load_ground_truth,
    PanelRunner, build_provider, calibrate, write_html_report,
)

population = load_population("examples/populations/us_adults.yaml")
survey     = load_survey("examples/surveys/household_finances.yaml")
truth      = load_ground_truth("examples/ground_truth/household_finances_truth.yaml")

runner = PanelRunner(
    provider=build_provider("anthropic", model="claude-haiku-4-5-20251001"),
    cache_path="runs/panel.cache.jsonl",
    max_calls=2500,
)
run = runner.run(population, survey, n=400, seed=42)

report = calibrate(run, truth, weighted=True)
print(report.topline_mae, report.weighting_improvement)
for cell in report.worst_subgroups(5):
    print(cell.subgroup_label, cell.mae, cell.worst_option)

write_html_report(run, "runs/report.html", report)
```

To compare two models on an identical panel, pass the same agent list to both:

```python
agents = sample_agents(population, n=400, seed=42)
run_a = runner_a.run(population, survey, n=0, agents=agents)
run_b = runner_b.run(population, survey, n=0, agents=agents)
```

## Cost control

Every run is cached to JSONL keyed by a content hash, written and flushed on arrival. Interrupt a run and re-issue the same command; it resumes and re-asks nothing. Re-rendering a report costs zero calls. Provider errors are deliberately *not* cached, since a 500 is not an answer and caching it would make the failure permanent.

Develop against `--provider mock`, which needs no key and no network, then switch to a real provider once the specs are right. Use `--dry-run` to see the call count before committing to it.

## Tests

```bash
python -m pytest tests -q
```

116 tests covering sampling determinism and marginal fidelity, spec validation errors, all four parser tiers including the ambiguity and refusal cases, calibration math against hand-computed values, raking convergence and its failure modes, cache resume, and an end-to-end run over the shipped examples.

## Limitations

- **Raking matches margins, not the joint distribution.** Standard caveat, applies to real survey weighting too.
- **Calibrating on one survey tells you about that survey.** A panel that nails consumer sentiment may be badly wrong on anything else. Accuracy is per-domain and does not transfer.
- **Attributes are sampled independently unless a joint constraint says otherwise.** Real demographics correlate in ways no reasonable spec fully captures.
- **A good MAE does not mean the panel is right.** It means the panel's aggregate landed near a real aggregate on the questions you checked. Two very different distributions of underlying "reasoning" can produce the same marginals.
- **Synthetic respondents are not people.** Every figure this tool produces is a claim about what a language model outputs when prompted to roleplay a demographic profile. The only reason to trust any of it is the comparison against real results, which is why that comparison is the product rather than a feature.

## License

MIT
