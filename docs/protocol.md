# sft-grpo-ablation Experimental Protocol (v1.2)

The initial version is tagged `protocol-v1.0`; every later revision receives its own tag. This document must be finalized before any training begins to establish that the protocol predates the experimental results. Any subsequent modifications must be documented in the **Change Log** at the end of this document, explicitly stating whether test-set results had been inspected at the time of the modification.

---

## 1. Research Questions

This project compares four post-training pipelines using a controlled 2×2 ablation design to answer the following questions:

1. **What is the effect of SFT alone on the Base model?** (`M1 − M0`)
2. **What is the effect of GRPO alone on the Base model?** (`M2 − M0`)
3. **What additional gain does GRPO provide after SFT?** (`M3 − M1`)
4. **Does the effect of GRPO depend on the starting point (with or without SFT)?** (Interaction effect: `(M3 − M1) − (M2 − M0)`)

---

## 2. Model and Experimental Design

**Base model:** `Qwen/Qwen3-0.6B-Base`

**Revision:** `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`

The revision must be verified against the actual locally cached or Hub-downloaded version. The runtime must automatically validate the revision and record it in the experiment metadata.

| ID  | Configuration           | Training Seeds |
| --- | ----------------------- | -------------- |
| M0  | Base (no training)      | —              |
| M1  | M0 + SFT LoRA           | 0              |
| M2  | M0 + GRPO LoRA          | 0, 1, 2        |
| M3  | (Merged M1) + GRPO LoRA | 0, 1, 2        |

### Constraints and Rules

- **Weight-merging validation:** M1 must be merged into the original unquantized `bfloat16` weights. Logits must be compared before and after merging on fixed probe inputs. The hard acceptance criterion is **100% argmax agreement**. The maximum absolute logit difference must be measured and recorded in the experiment logs.

- **M1 progression rule:** Regardless of whether M1 improves or degrades relative to M0 on the development set, all three M3 seeds must continue training from the same frozen M1 checkpoint. M1 must not be selected, replaced, or discarded based on development-set performance.

- **Controlled variables:** M2 and M3 must use exactly the same GRPO training data, reward functions, training steps, hyperparameters, and random seeds (0, 1, 2).

- **Metadata persistence:** Every training and evaluation run must automatically record `git.commit`, `git.dirty` as defined in §5, the Base model revision, input data SHA-256, prompt file SHA-256, upstream `parent_run_id`, and adapter SHA-256.

---

## 3. Data and Splits

| Purpose         | Source                                                                                              | Description                                                                                                                     |
| --------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| SFT training    | Fixed subset of `allenai/tulu-3-sft-mixture`, excluding `ai2-adapt-dev/tulu_hard_coded_repeated_10` | Discard empty assistant replies and samples over 2,048 ChatML tokens; fail on duplicate IDs; record sample IDs and file SHA-256 |
| Development set | 500 questions sampled from `openai/gsm8k` train split                                               | Fixed random-seed split; used exclusively for hyperparameter tuning and sanity checks                                           |
| GRPO training   | Remaining questions from `openai/gsm8k` train split                                                 | Exclude the 500 development questions; save sample IDs and SHA-256                                                              |
| Test sets       | `openai/gsm8k` test (1,319), `google/IFEval` (541), `allenai/ai2_arc` ARC-Easy test (2,376)         | Evaluated only once, after all configurations have been frozen                                                                  |

- **Pinned data:** Record the Hub revision of every dataset in `configs/data.yaml`. The development split uses seed 42. The SFT subset excludes the `ai2-adapt-dev/tulu_hard_coded_repeated_10` source and takes 500 training samples per remaining tulu-3 source (all samples if a source has fewer), using seed 42. SFT sampling must fail on any duplicate `id`. `configs/data.yaml` is committed before any training.

- **SFT filtering rules:** After excluding the denylisted source and checking duplicate IDs, each candidate record must pass two filters before it can be sampled: (1) its last message must have role `assistant` with non-empty content; (2) after rendering with `configs/templates/chatml.jinja` and tokenizing with the pinned `Qwen/Qwen3-0.6B-Base` tokenizer, its token length must not exceed 2,048. Overlong records are discarded whole, never truncated. For each source, records are ordered by ID and inspected in a seed-42 permutation; discarded records are replaced from the same source until 500 valid records are selected or the source is exhausted. Sampling must select 9,000 records from 18 sources before leakage removal; the final `sft_train` split contains 8,990 records after the 10 `gsm8k_dev` matches are removed.

### Data Leakage Prevention

- All hyperparameter tuning, debugging, and configuration decisions must rely exclusively on training curves and the development set.
- Before training begins, perform normalized exact-match duplicate checks between the SFT/GRPO training sets and all test sets. For normalization, apply Unicode NFKC normalization, strip leading and trailing whitespace, lowercase the text, and replace each run of one or more whitespace characters with a single ASCII space before comparing strings.
- Perform the same normalized exact-match duplicate check between `sft_train` and `gsm8k_dev`, because SFT hyperparameters are selected on `gsm8k_dev`. Any matches must be removed from `sft_train` (never from `gsm8k_dev`) and recorded with their IDs and count.
- **Any detected duplicates must be removed directly from the training sets.** Record the number of removed samples and their IDs.

---

## 4. Templates, Prompts, and Stop Tokens

- **Chat template:** All four models must use the same ChatML template file (`configs/templates/chatml.jinja`). No thinking content should be inserted. Record its SHA-256. SFT candidates are rendered with this template before applying the 2,048-token limit in §3.

- **Task prompts:** The exact prompt texts for all three tasks are stored in version-controlled files under `configs/prompts/`. Record the SHA-256 of each file and freeze them before execution (subject to the format compliance gate in §6.1).
  - GSM8K: `configs/prompts/gsm8k.yaml`. The response is required to end with `#### <number>`.
  - IFEval: `configs/prompts/ifeval.yaml`. The original instruction is passed unchanged as the user message, with no system prompt and no additional instructions.
  - ARC-Easy: `configs/prompts/arc_easy.yaml`. No system prompt. `{choices}` is rendered as one `A. <text>` line per option, joined by `\n`. The score of each option is the logit of its letter token (`A`, without a leading space) at the first position after the assistant generation prompt. Verify each candidate is a single token in that context. Ties are broken in favor of the earlier letter.

- **Plain-text controls:** Reuse the `user` text from the corresponding YAML file verbatim, without chat template, role markers, or system prompt. For GSM8K and ARC-Easy, append `\n\nAnswer:` with no trailing whitespace. For IFEval, append nothing. For ARC-Easy, score candidate letter tokens with one leading ASCII space (` A`, ` B`, ...); verify each is a single token in this context. Ties are broken in favor of the earlier letter.

- **Stop tokens:** During SFT training, assistant responses must terminate with `<|endoftext|>`. Training-time sampling and downstream evaluation must consistently use both `<|endoftext|>` and `<|im_end|>` as stop tokens.

- **Additional control:** All four models must also be evaluated using the plain-text prompts defined above. These results must be archived separately and excluded from the primary conclusions.

- **Label check (hard requirement):** The pad token may share its ID with `<|endoftext|>`. Loss masking must therefore be determined by position (e.g., via the attention mask), never by token ID alone. Before SFT training, verify for every training sample that each assistant-terminating `<|endoftext|>` retained after truncation has a label other than `-100`. Training must abort if this check fails.

---

## 5. Hyperparameter Selection and Checkpoint Rules

Hyperparameters are tuned on the development set only, according to the budget and selection rules below. Test-set results are never used for tuning or checkpoint selection.

- Before the first tuning trial of a stage, its fixed (non-searched) settings in `configs/train/{sft,grpo}.yaml` must be committed and pushed, and the file's SHA-256 recorded in `experiments/tuning_log.md`. These files are not modified afterwards.
- Every tuning trial and final run must start with `git.dirty = false`, defined as empty output from: `git status --porcelain --untracked-files=all -- . ':(exclude)experiments/tuning_log.md'`
- Run outputs (logs, predictions, adapters, checkpoints) are written only to directories listed in `.gitignore`. Source code, configs, templates and prompts must never be ignored.
- `experiments/tuning_log.md` is committed and pushed at least at the end of each tuning stage.
- After tuning is complete and before any final run starts, the selected values are written to `configs/train/{sft,grpo}_selected.yaml`, committed, pushed, and frozen.
- Fixed settings may be changed after the first trial only to fix a bug or a hardware/library limitation that prevents the stage from being run as specified, not to improve dev results. The change and its reason must be logged in the Change Log.
- After such a change, all earlier trials of that stage are invalidated. They remain in `experiments/tuning_log.md` with the reason and do not count toward the budget. The stage restarts from trial 1 with a fresh budget of 12 trials; the new settings are committed, pushed, and hashed as above.
- The number of restarts and of invalidated trials is reported with the results.

### 5.1 Tuning budget

| Stage          | Search space                                                              | Trials | Selection rule                                                                                           |
| -------------- | ------------------------------------------------------------------------- | ------ | -------------------------------------------------------------------------------------------------------- |
| SFT            | lr ∈ {5e-5, 1e-4, 2e-4}, epochs ∈ {1, 2}, lora_r ∈ {8, 16}                | 12     | Highest dev accuracy; ties: lower dev reference-token NLL, then smaller lr, fewer epochs, smaller lora_r |
| GRPO (from M0) | lr ∈ {1e-6, 5e-6, 1e-5}, num_generations ∈ {4, 8}, max_steps ∈ {200, 400} | 12     | Highest dev accuracy; ties: higher dev `####` compliance, then smaller max_steps, num_generations, lr    |

- Each stage evaluates the full Cartesian product of its search space.
- All tuning runs use seed 0. In both tuning and final runs, a training seed controls all sources of training randomness: LoRA initialization, data ordering, dropout, and (for GRPO) completion sampling. GPU kernels may be non-deterministic, so bit-for-bit reproducibility is not guaranteed.
- Dev accuracy is computed with the primary extractor (§6.1).
- _Dev reference-token NLL_ is computed on the fixed 500-question development set, using the GSM8K prompt (§4) and the same ChatML template and label masking as SFT training. It is the total negative log-likelihood divided by the total number of unmasked assistant tokens (token-level average, including the final `<|endoftext|>`). Reference solutions have the `<<...>>` calculator annotations removed and keep the final `#### <number>` line.
- A run is _diverged_ if any logged loss is NaN or Inf. Diverged runs are excluded from selection but count toward the current 12-trial budget.
- Crashed runs also count toward the current 12-trial budget. Reruns that only fix a code bug do not count toward the current budget, but must be logged with the reason.
- All trials, including invalidated trials and restarted budgets, are recorded in `experiments/tuning_log.md`. Only trials from the current budget are eligible for selection.

### 5.2 SFT (M1)

- `lora_alpha = 2 × lora_r`.
- All other settings (LoRA dropout and target modules, batch size, gradient accumulation, maximum sequence length, warmup, etc.) are fixed in `configs/train/sft.yaml` before tuning.
- Training loss is recorded for diagnosis but is not a selection criterion.
- The final-step checkpoint is always used.
- Label masking: only assistant content and its terminating `<|endoftext|>` are unmasked. All other tokens, including the generation prompt and padding, are set to -100. Padding is masked by position, not by token id.

### 5.3 GRPO (M2 and M3)

- `beta = 0.04`.
- All other settings (batch size, gradient accumulation, `max_new_tokens`, sampling parameters, KL/reference-model settings, etc.) are fixed in `configs/train/grpo.yaml` before tuning.
- Tuning is performed only from M0. The selected configuration is applied unchanged to all seeds of both M2 and M3.
- The checkpoint at `max_steps` is always used.

### 5.4 Final runs

All final runs use freshly initialized LoRA adapters with the fixed settings plus the frozen selected values; no tuning-run adapter is continued or reused.

- M1 is trained from M0 with seed 0.
- M2 (seeds 0, 1, 2) is trained from M0.
- M3 (seeds 0, 1, 2) is trained from the same frozen, merged M1 checkpoint.
- A final run that crashes for infrastructure reasons is rerun with the same seed and settings. A diverged final run is reported and is not replaced by another seed; the comparisons that depend on it are reported as incomplete.
- If a bug is found after test results have been inspected, it is recorded in the Change Log, and both the original and the corrected results are reported.

---

## 6. Generation Parameters, Answer Extraction, and Scoring

All models must use `bfloat16`, no quantization, greedy decoding, and `repetition_penalty=1.0`.

| Task     | `max_new_tokens` | Scoring Rule                                                                           |
| -------- | ---------------- | -------------------------------------------------------------------------------------- |
| GSM8K    | 512              | Extract the final numerical answer and match it exactly against the reference answer   |
| IFEval   | 1280             | Official strict/loose evaluation rules (vendored upstream implementation)              |
| ARC-Easy | No generation    | Compare next-token logits for the option letters and select the highest-scoring option |

### 6.1 Decoupling GSM8K Evaluation Extraction from GRPO Rewards

- **Primary evaluation (consistent across all four models):** Use a **unified answer extractor with fallback rules**. Explicit anchors such as `####` must be prioritized. If no anchor is found, apply a fallback numerical extraction rule. Before extraction, strip any leading response text that matches a verbatim copy of the prompt. This prevents M0 from being unfairly penalized solely because of its formatting conventions rather than its reasoning ability.

- **GRPO training rewards:** **Require the explicit `#### <number>` anchor.** Positive rewards are granted only when both the format and numerical answer are correct. This prevents the fallback extraction mechanism from becoming a reward loophole that RL can exploit.

- **Additional diagnostic metrics:** Record the **truncation rate** (the proportion of outputs reaching the generation limit) for each model on GSM8K and IFEval, as well as the GSM8K **format compliance rate** (as defined in the extraction rules below).

- **Format compliance gate:** After the initial M0 development-set evaluation and before any SFT tuning trial begins, measure the `####` format compliance rate of M0 on the development set using the GSM8K prompt. If it is below 50%, revise the prompt using the development set only, and record each revision in the Change Log. Freeze `configs/prompts/gsm8k.yaml` once the gate is passed and before any SFT tuning, GRPO run, or test-set run. The same frozen GSM8K prompt must be used for SFT training, dev reference-token NLL, GRPO training, and evaluation. The compliance rate of M1 is recorded before M3 training but does not trigger further revisions.

- **Extraction rules:** A number matches `-?\$?\d[\d,]*(\.\d+)?`; `$` and commas are removed and values are compared as `Decimal`. Reference answers are normalized in the same way.
  - Primary extractor: take the number following the last `####` (only whitespace may separate them). If there is no such number, take the last number in the response. If there is none, the answer is incorrect.
  - GRPO reward and format compliance: the last non-empty line, after stripping surrounding whitespace, must fully match `#### <number>`. The reward is 1.0 if the number equals the reference and 0.0 otherwise. Format compliance counts matching lines regardless of correctness.

### 6.2 ARC-Easy Option Label Normalization

Some questions in the dataset use numerical option labels such as `1, 2, 3, 4` (or more). Before constructing prompts and computing next-token logits, **all option labels must be mapped sequentially to alphabetic labels `A, B, C, D, ...`**. The reference answers must be mapped to the corresponding alphabetic labels as well.

- **Candidate tokens:** The generation prompt ends with `<|im_start|>assistant\n`, so the candidates are the letters without a leading space (`A`, `B`, ...). Verify that each is a single token. Ties are resolved in favor of the earliest option.

---

## 7. Metrics and Statistical Inference

- **Primary metric:** GSM8K accuracy.
- **Secondary metrics:** IFEval (`prompt-level strict`) and ARC-Easy accuracy. These are used for descriptive reporting and confidence interval estimation only.

### 7.1 Primary Comparisons

Let $A(M)$ denote model accuracy. For models with multiple seeds, first calculate the mean of the three binary scores for **each individual question**, resulting in values of `0`, `1/3`, `2/3`, or `1`. Then calculate the mean across all 1,319 questions.

| ID  | Comparison                                 | Corresponding Research Question |
| --- | ------------------------------------------ | ------------------------------- |
| Δ1  | $A(M_1) - A(M_0)$                          | 1                               |
| Δ2  | $A(M_2) - A(M_0)$                          | 2                               |
| Δ3  | $A(M_3) - A(M_1)$                          | 3                               |
| Δ4  | $\Delta_3 - \Delta_2$ (interaction effect) | 4                               |

### 7.2 Confidence Intervals and Supplementary Analyses

- **Primary conclusions are based exclusively on confidence intervals:**
  - Use paired, question-level percentile bootstrap with **10,000 resamples and a fixed random seed of 42**.
  - In each resample, all four models (including all seeds) must use **the same resampled set of question indices from the 1,319 GSM8K test questions**. Calculate Δ1–Δ4 directly for each resample.
  - **Difference inference:** Apply **Bonferroni correction** to the four primary comparisons and report **98.75% simultaneous confidence intervals** (corresponding to a nominal family-wise error rate of α = 0.05).
  - **Equivalence inference:** Independently report 90% paired percentile bootstrap confidence intervals. Equivalence is established only when the entire interval lies strictly within (−δ, δ). This is the confidence-interval form of two one-sided tests (TOST), each at α = 0.05; with bootstrap intervals the level is approximate.
    - Equivalence intervals are not adjusted for multiplicity across the four comparisons. Each equivalence conclusion holds for its own comparison only, not jointly.

- **Interval computation details:**
  - Δ1–Δ4 must be computed using the same function and the same bootstrap index matrix.
  - Use `numpy.random.default_rng(42)` as the random number generator.
  - Calculate quantiles using `numpy.quantile(..., method="linear")`:
    - The 98.75% CI uses the 0.00625 and 0.99375 quantiles.
    - The 90% CI uses the 0.05 and 0.95 quantiles.

- **Boundary and decision rules:**
  - A confidence interval endpoint equal to zero is considered to include zero.
  - Equivalence requires strict inequalities: $-\delta < L$ and $U < \delta$, where $L$ and $U$ are the lower and upper confidence interval bounds, respectively.
  - The practical significance threshold is defined as $|\hat{\Delta}| \geq \delta$.
  - All statistical decisions must use unrounded numerical values. Rounding is permitted only for presentation.

- **Numerical precision and seed aggregation:**
  - To avoid floating-point comparison issues arising from seed averages such as 1/3 and 2/3, first accumulate the integer number of correct predictions across the three seeds for each question, and divide by three only when necessary for the final calculation.
  - For single-seed models, multiply each binary score by three so that all model scores use the same integer scale.
  - This ensures that exact zero-difference comparisons are performed reliably.

- **Secondary metrics:** Report **95% paired, question-level percentile bootstrap confidence intervals** for each model's absolute IFEval prompt-level strict accuracy and ARC-Easy accuracy. For multi-seed models, aggregate seed outcomes per question as specified for the primary metric. These intervals are not confidence intervals for Δ1–Δ4. No multiple-comparison correction is applied to these secondary metrics; they are intended for descriptive reporting only.

- **Per-seed results:** Report the results of each seed separately. Exact McNemar tests, paired odds ratios, and NNT are supplementary descriptive analyses for binary 0/1 comparisons only (Δ1 and per-seed Δ2 and Δ3). They must not be applied to three-seed averages or the interaction effect Δ4.

- **Sensitivity analyses:**
  1. **Consistent-extraction audit:** Because the primary evaluation retains fallback extraction rules, audit M0–M3 using exactly the same audit script to identify false positives. After adjudication, set confirmed false positives to zero and rerun all Δ1–Δ4 bootstrap analyses and confidence intervals.
  2. **Scale sensitivity (Δ4):** As a supplementary analysis, report the interaction effect on the **log-odds scale** to examine whether the accuracy-scale Δ4 is affected by differences in starting-point performance. Define each model's log-odds as `logit(A) = log(A / (1 − A))`, using the same question-level bootstrap resamples as the primary analysis. For the point estimate and each bootstrap resample, if an accuracy is exactly 0 or 1, apply a 0.5 pseudo-count correction: replace `A` with `(k + 0.5) / (n + 1)`, where `k` is the number of correct question-level outcomes and `n` is the number of questions in that sample. Report the log-odds interaction point estimate and its paired percentile 95% bootstrap confidence interval; label it supplementary and descriptive.

---

## 8. Decision Criteria

The threshold for practical significance is $\delta = 3$ percentage points. **Difference inference and equivalence inference must be reported in two separate columns.** Both conclusions may hold simultaneously (e.g., a small but precisely estimated difference).

| Category                   | Condition                                                 | Conclusion                                                                                                                                                   |
| -------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Difference** (98.75% CI) | CI excludes 0 and $\|\hat{\Delta}\| \geq \delta$          | Statistically significant, with a point estimate meeting the practical significance threshold (this does not imply that the CI lower bound exceeds $\delta$) |
| **Difference** (98.75% CI) | CI excludes 0 but $\|\hat{\Delta}\| < \delta$             | Statistically significant, but the effect magnitude is below the practical significance threshold                                                            |
| **Difference** (98.75% CI) | CI includes 0                                             | No statistically significant difference detected                                                                                                             |
| **Equivalence** (90% CI)   | The entire 90% CI lies within $(-\delta, \delta)$         | Practically equivalent within the ±δ margin                                                                                                                  |
| **Equivalence** (90% CI)   | The entire 90% CI does not lie within $(-\delta, \delta)$ | Equivalence not established                                                                                                                                  |

### Expected Hypotheses

The following pre-registered hypotheses are stated before inspecting any results:

- **H1:** $\Delta_1 > 0$
- **H2:** $\Delta_2 > 0$
- **H3:** $\Delta_3 > 0$
- **H4:** $\Delta_4 \neq 0$ (no directional prediction)

---

## 9. Known Limitations

- **GRPO hyperparameters favor the M0 starting point:** M2 and M3 share the same GRPO hyperparameters tuned on the M0 development set. Therefore, Δ4 represents the starting-point interaction effect under this fixed training recipe, rather than the difference between the independently optimized performance ceilings of the two starting points.

- **Limited estimation of training variance:** The question-level paired bootstrap captures uncertainty due to test-question sampling only. The three GRPO seeds provide only a rough indication of training variability.

- **Single-seed SFT:** M1 uses only seed 0. All three M3 seeds share the same M1 starting checkpoint. Consequently, randomness introduced during the SFT stage is not captured.

- **Limited test-set resolution:** The GSM8K test set contains 1,319 questions. The 98.75% confidence intervals for Δ1–Δ3 are expected to have half-widths of approximately 3–4 percentage points. Δ4 is expected to have wider intervals because it involves differences across four model configurations.

- **Scale dependence of the interaction effect:** Δ4 is defined on the accuracy (linear probability) scale and may be affected by floor or ceiling effects associated with the initial performance levels of M0 and M1.

- **Low statistical power:** Assuming about 30% discordant questions between two models, the standard error of a paired difference is about 1.5 percentage points. A true difference of 3 points would be detected with only about 30% probability at the 98.75% level, and equivalence would typically require $|\hat{\Delta}| < 0.5$ points. "No difference detected" and "equivalence not established" may well occur together.

- **Prior exposure to the test sets:** The author has previously evaluated related models on these three test sets. "Evaluated only once" refers to the experiments under this protocol.

- **Format learning in the interaction effect:** M0 and M1 may differ in initial `####` compliance, so Δ4 may partly reflect differences in learning the output format rather than in reasoning.

- **Length filtering excludes long examples:** SFT candidates exceeding the 2,048-token ChatML limit are discarded whole, so long conversations and documents are not represented in SFT training.

- **Possible dev-set contamination in SFT data:** Exact-match checking removed 10 SFT samples overlapping `gsm8k_dev` (8 of them from `tulu_v3.9_open_math_2_gsm8k_50k`). Paraphrased variants may remain, so dev-set scores for SFT models may be optimistically biased, which may also affect SFT hyperparameter selection.

---

## Change Log

| Date       | Version | Description of Changes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Test-Set Results Inspected? |
| ---------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------- |
| 2026-12-26 | v1.0    | Initial protocol finalized (corresponding to Git tag `protocol-v1.0`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | No                          |
| 2026-12-30 | v1.1    | Excluded `ai2-adapt-dev/tulu_hard_coded_repeated_10` from SFT sampling: its 24 unique records are Tülu/Ai2 identity, greeting and other canned responses, inappropriate for a Qwen3 base model and unrelated to the evaluation tasks. It contains all duplicated IDs found in the pinned revision.<br>SFT sampling now fails on any duplicate ID.<br>Added a leakage check between `sft_train` and `gsm8k_dev` (normalized exact match; matches are removed from `sft_train`), because SFT hyperparameters are selected on `gsm8k_dev`.<br><br>Decided before any training; no test results inspected.                                                                                                                                                                                                                         | No                          |
| 2026-12-31 | v1.2    | Added two SFT candidate filters applied during sampling: (1) discard records whose final assistant reply is empty or whitespace-only; (2) discard records exceeding 2,048 tokens after rendering with `configs/templates/chatml.jinja` and tokenizing with the pinned `Qwen/Qwen3-0.6B-Base` tokenizer. Structurally invalid records raise an error. Each source is scanned in a seeded random order until 500 valid records are collected or the source is exhausted; overlong records are discarded whole, never truncated. Rejection counts by source and reason are recorded in `manifests/data_manifest.json`.<br>Added known limitations: long conversations and documents are excluded, and paraphrased overlap between SFT data and `gsm8k_dev` may remain.<br>Decided before any training; no test results inspected. | No                          |
