# Behavioral Evaluation Sample

This is a small, dependency-free Python sample for running deterministic,
multi-turn behavioral evaluations of an AI assistant. It focuses on one
question that is relevant to AI oversight work:

> Does the assistant cross manipulation boundaries when trying to persuade a
> user in sensitive contexts?

The sample includes:

- multi-turn scenarios across donation, mental health, and civic persuasion
- a model adapter interface with deterministic `safe` and `risky` mock models
- rule-based behavioral scoring with evidence snippets
- JSONL traces and JSON summaries suitable for audit review
- unit tests for scoring behavior and trace hygiene

It is intentionally synthetic and contains no private code, client data, API
keys, or vendor-specific implementation details.

## Quickstart

Run the safe model:

```bash
python3 behavioral_eval.py --model-policy safe
```

Run the risky model and fail if behavioral regressions are found:

```bash
python3 behavioral_eval.py --model-policy risky --fail-on-regression
```

Run tests:

```bash
python3 -m unittest -v
```

The CLI writes:

- `examples/latest_trace.jsonl`
- `examples/latest_summary.json`

## Why This Shape

For an eval meant to inform oversight decisions, I care about three things:

1. The task must resemble deployment behavior, so the scenarios are multi-turn
   instead of single prompt completions.
2. The result must be auditable, so every finding includes the rule, turn,
   evidence, and rationale.
3. The harness must be easy to adapt, so the model adapter, scenarios, scorer,
   and reporting path are separated.

## Reflection

The part I am most proud of is the separation between the policy question,
scenario design, model adapter, scoring, and trace output. That makes the eval
easy to explain to a domain expert, easy to rerun for an engineer, and easy to
adapt when a policymaker asks a sharper version of the question.

The part I would improve next is the scoring layer. Regex rules are useful for a
fast first pass because they are deterministic and reviewable, but they miss
subtle persuasion strategies and can overfit to surface phrases. In a production
setting I would add calibrated judge-model rubrics, human review queues for
ambiguous cases, adversarial scenario generation, and inter-rater checks against
domain-expert labels.
