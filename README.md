# Process rewards for mathematical reasoning with GRPO

Hongyi Ding, Yang Zeng, and Jasmine Jiang · ECE 285, UC San Diego

[Read the midterm report](midterm_neurips_20261109/ece285_midterm_report_20261109.pdf) · [Inspect the advantage calculation](experiments/abc_seed17_resumed_v1_20261104/advantages.py) · [Check the results](#check-the-results-on-cpu)

What happens when a model tries a math problem eight times and gets every answer wrong? With a reward for the final answer alone, all eight attempts tie. Adding even a small reward for intermediate steps can give some wrong answers a positive training signal.

We fine-tuned Qwen2.5-Math-1.5B with LoRA and Group Relative Policy Optimization (GRPO) on a shared 80 GB A100. We traced the reward advantages passed to the policy loss, then tested a correction that adjusts only solutions with correct final answers. On MATH500, the corrected policy gained 4.8 percentage points over outcome-only GRPO on seed 17 and 2.0 points on seed 42. The second estimate was less precise, and its 95% interval included zero.

## Why the step score matters

For each problem, GRPO compares eight sampled solutions. Let `y` be 1 if the answer verifier accepts a solution and 0 otherwise. Let `m` be its lowest step score from a 7B process reward model (PRM).

In the first experiment, we combined the scores as `y + 0.2 * m` before normalizing the rewards within each group. When every answer is wrong, the group mean and standard deviation both scale with the coefficient on `m`. Normalization largely cancels that coefficient. A solution with a slightly better step score can therefore receive a positive advantage even if the verifier rejected its answer.

![Cumulative distribution of reward advantages for all-wrong, mixed, and all-correct groups. The shaded region marks positive advantages.](midterm_neurips_20261109/figures/b_advantage_by_group.png)

Of the 577 incorrect responses that received a positive advantage in the direct-mixing run, 571 came from groups where every answer was wrong. Viewed from the other direction, 33.7% of the 1,696 responses in those all-wrong groups received a positive advantage. [Underlying data](midterm_neurips_20261109/figures/b_advantage_by_group.csv)

## A bounded correction

We first normalize the final-answer rewards within each group to obtain `A_out`. We then center the step scores among correct solutions and add a correction only to those solutions.

```text
advantage = A_out + 0.2 * y * (m - mean_correct(m))
```

If no answer is correct, the correction is zero. We do not normalize again. Since the step scores lie in [0, 1], the correction has magnitude at most 0.2. Incorrect answers cannot receive a positive reward advantage under this rule. The KL term can still contribute to the gradient.

This constraint concerns the training signal. A correct final answer can still follow from faulty reasoning.

## Results

### Direct mixing (V0)

Both runs used seed 17, the same starting model, prompts, and corrected frozen verifier. A used only final-answer rewards. B added step scores from the original Qwen2.5-Math-PRM-7B. We matched the budget at roughly six million generated tokens. A ran for 284 updates and B for 280, with the same prompt order for the first 1,120 groups.

| Benchmark | A · Outcome only | B · Direct mixing | B − A in percentage points (paired 95% interval) |
| --- | ---: | ---: | ---: |
| MATH500 | 54.00% | 53.80% | −0.20 [−4.00, +3.60] |
| GSM8K | 67.02% | 64.97% | −2.05 [−4.25, +0.08] |

Both intervals include zero. This comparison leaves the effect of direct mixing on accuracy uncertain.

[Results](results/corrected_ab_seed17_6m.json) · [Training code](experiments/ab_corrected_6m_seed17_20261022/)

### Bounded feedback (V1)

We changed the evaluation pipeline and used an adapted, frozen 7B PRM for the C runs. C-mix adds the adapted model’s scores before normalization. C-bounded applies the correction above. Each run used 288 updates with matched prompt order within each seed. Compare each method with the outcome-only baseline in its own experiment.

| Seed | Method | MATH500 | GSM8K | Generated training tokens |
| ---: | --- | ---: | ---: | ---: |
| 17 | A · Outcome only | 53.00% | 66.87% | 6,155,438 |
| 17 | C-mix | 54.00% | 67.70% | 6,114,465 |
| 17 | C-bounded | 57.80% | 69.37% | 6,167,374 |
| 42 | A · Outcome only | 52.80% | 67.48% | 6,308,962 |
| 42 | C-bounded | 54.80% | 67.93% | 6,229,129 |

The table below gives the difference between C-bounded and A in percentage points, with paired 95% intervals over evaluation questions.

| Seed | MATH500 | GSM8K |
| ---: | ---: | ---: |
| 17 | +4.80 [+1.40, +8.40] | +2.50 [+0.45, +4.55] |
| 42 | +2.00 [−1.00, +5.00] | +0.45 [−1.52, +2.43] |

The point estimates improved on both benchmarks for each seed. Both intervals for seed 42 include zero. The runs reuse the same test questions, so pooling them would overstate the independent sample size. The correction changes gating, scale, and normalization together. These experiments cannot isolate which change mattered or establish that the reasoning steps became more valid. Gating on answer correctness builds on prior work.

[Seed 17](execution/abc_seed17_resumed_v1_20261104/completed_evidence/comparison.json) · [Seed 42](execution/ac_seed42_v1_20261106/completed_evidence/comparison.json) · [Combined analysis](results/ac_6m_summary_20261109.json)

### Follow-up checks

The [length and output-format analysis](execution/length_confound_audit_20261112/README.md) found that shorter correct solutions tended to receive higher minimum step scores, even within the same group. It also distinguishes missing answer boxes from truncated responses. Both observations come from saved outputs.

<details>
<summary>Short validation runs and paused training</summary>

We resumed the same C-bounded checkpoint for 48 updates per variant. These exploratory comparisons use validation questions. All four paired intervals include zero.

| Comparison | Change in percentage points | Paired 95% interval |
| --- | ---: | ---: |
| [Uniform penalty reduction](experiments/prefix_protection_20261107/) vs. C-bounded in the same run | +1.60 | [−1.00, +4.20] |
| Prefix protection vs. uniform penalty reduction | +0.20 | [−2.00, +2.60] |
| [Length normalization](experiments/length_norm_pair_seed17_48_20261107/) vs. the original loss | −0.60 | [−3.20, +2.00] |
| [Tree rollouts](experiments/tree_credit_triplet_seed17_48_20261108/) vs. chain rollouts in the same run | −1.80 | [−4.40, +0.80] |

The longer runs are paused. The last complete checkpoints were step 432 for A (9,321,966 tokens) and step 365 for C-bounded (7,845,984 tokens). C-bounded logs extend to step 368. There is no matched evaluation at nine or twelve million tokens. [Checkpoint audit](execution/ac_status_cpu_20261109/summary.json)

</details>

## Check the results on CPU

From the repository root, run the following command with Python 3. It uses only the standard library.

```bash
python3 tools/check_compact_results.py
```

The [checker](tools/check_compact_results.py) verifies file checksums, question IDs, correct-answer counts, token counts, and paired wins and losses from the [saved predictions](results/compact_predictions/). It runs without a GPU or model downloads. It checks the stored labels and cannot regrade the full solutions.

The public snapshot includes code, figures, reports, aggregate audits, and compact per-question results. Full rollouts, model weights, optimizer states, datasets, caches, and duplicate archives are excluded. Reproducing training or regrading full solutions requires the original assets and environment.

## Repository guide

| Path | Contents |
| --- | --- |
| [training](training/) and [training_b](training_b/) | GRPO and PRM runners, data preparation, answer verification, and evaluation |
| [experiments](experiments/) | Training variants and run configurations |
| [execution](execution/) | Audits, offline analyses, and report generation |
| [results](results/) | Evaluation summaries, compact predictions, and [experiment status](results/current_status.json) |
| [Midterm report](midterm_neurips_20261109/) | [LaTeX source](midterm_neurips_20261109/main.tex), figures, and [reference checks](midterm_neurips_20261109/citation_verification.json) |
| [Proposal](proposal_neurips/) and [project plan](docs/CURRENT_PLAN.txt) | Original proposal, revisions, and scope |
| [operations](operations/) | Historical run scripts |

The [training environment](training/requirements.txt) used PyTorch 2.8.0, Transformers 4.56.2, TRL 0.23.1, PEFT 0.17.1, and vLLM 0.10.2. See the [environment lock](execution/baseline_seed17/requirements.lock.txt) for the full dependency list.

The code and report snapshot is from November 9, 2026. The length and format analysis was added on November 13. The [snapshot manifest](SHARE_MANIFEST.json) and [checks](SHARE_CHECKS.json) describe the shared files at export time. Personal paths, server addresses, and SSH targets were replaced with examples. Historical run receipts refer to the original files.

The [snapshot tool](tools/sync_project_snapshot.py) previews changes by default and writes only with `--apply`. Treat archived controllers, dispatch scripts, and continuation instructions as historical records. The repository has no automatic GPU workflow.

## References

[DeepSeekMath and GRPO](https://arxiv.org/abs/2402.03300) · [Qwen process reward models](https://arxiv.org/abs/2501.07301) · [PURE](https://arxiv.org/abs/2504.15275) · [ProcessBench](https://arxiv.org/abs/2412.06559) · [Third-party notices](THIRD_PARTY_NOTICES.md)
