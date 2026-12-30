# How we work: the experiment cycle

Our own lifecycle for this project. Work moves in short, numbered cycles. Each cycle asks one question and ends in a decision.

```
Research -> Plan -> Implement -> Test -> decision
   ^                                       |
   +------------- next cycle --------------+
```

Each cycle is one file, `experiments/NNN-name.md`, copied from [the template](../experiments/_template.md). The log is in [experiments/README.md](../experiments/README.md).

## The four phases

| Phase | Question | Output | Done when |
|---|---|---|---|
| **Research** | What do we know, and what is the biggest unknown? | Findings from papers, earlier cycles and the data itself | One question is chosen |
| **Plan** | What do we expect, and what result would prove us wrong? | Hypothesis, one change, metric, pass and fail thresholds, budget | **You approve it, and it is committed** |
| **Implement** | Does the code do what the plan says? | Code, sanity checks, trained model, validation results | Sanity checks pass and the runs finish |
| **Test** | Was the hypothesis right? | Result against the threshold, failure review, verdict | **You agree the decision** |

You approve twice: the plan before any training time is spent, and the decision at the end. Between those, the AI works on its own within the budget.

## Rules

1. **Write the hypothesis before the result.** The plan is committed before training starts. If it has to change afterwards, add a dated note; never edit the original.
2. **Change one thing per cycle.** Otherwise the result cannot be explained.
3. **Tune on validation, judge on test.** Implement may use the validation set freely. The test set is run once, in the Test phase.
4. **Freeze the evaluation.** The benchmark code and test set do not change within a cycle. Changing them is a cycle of its own, and the baselines are then re-run.
5. **Always compare with baselines:** a constant answer, the original SyncNet, and our best model so far.
6. **Log every run,** including crashes and failures, with commit, config, seed and data manifest hash.
7. **Fail loudly.** Bad samples are counted and skipped, never replaced.

## Two kinds of check

Keep these apart. The old model failed because nobody did the first.

- **Sanity checks (Implement): is the code right?** It can overfit 20 clips. Shuffled audio falls to chance. Labels are balanced. The loss is not sitting at its theoretical floor.
- **Hypothesis test (Test): is the idea right?** One measurement on held-out data against the threshold set in the plan.

If a sanity check fails, the result says nothing about the hypothesis. Fix the code first.

## Verdicts

| Verdict | Meaning | Usual next step |
|---|---|---|
| **Supported** | Met the pass threshold | Adopt it as the new baseline |
| **Rejected** | Met the fail threshold | Record why; go back to Research |
| **Inconclusive** | In between, or seeds disagree | One more run if cheap, otherwise move on |
| **Invalid** | Bug, leak or broken data | Fix it and repeat the same plan |

A rejected hypothesis is a finished cycle, not a failure.

## Cycles inside cycles

- **Within Implement:** many quick training runs, judged on validation only. Autonomous runs are fine here, within the budget.
- **Across the project:** the stages in [plan.md](plan.md) are the roadmap. A stage takes as many cycles as it needs.
- **Ordinary software,** such as the Rust tool, uses the same four phases. The hypothesis becomes an acceptance test, for example "ONNX and PyTorch give the same offset on every test clip".

## Where the ideas come from

We found no established AI-DLC for data science or ML to adopt whole, so this borrows from:

- **[AWS AI-DLC](https://github.com/awslabs/aidlc-workflows):** the AI does the work, a person approves at set points, and decisions live in the repo. We left out its installer, roles and hooks.
- **[CRISP-ML(Q)](https://arxiv.org/abs/2003.05155):** quality checks in every phase, not only at the end. We left out its deployment and maintenance detail.
- **[autoresearch](https://github.com/karpathy/autoresearch):** baseline first, frozen evaluation, and a log of every run. It keeps whatever scores best on validation; we add a written hypothesis and a separate test set.
