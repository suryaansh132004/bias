# LLM Bias Audit: MVP Pipeline Documentation

| | |
|---|---|
| **Author** | Suryaansh Guleria |
| **Institution** | Manipal Institute of Technology |
| **Dataset** | WildChat (`allenai/WildChat`), English first-turn conversations |
| **MVP sample** | 400 annotated gold-set candidates → 247 analysis rows (232 conversations) |
| **Target scale** | ~25,000 normalized conversations |

---

## 1. Project Overview & Objectives

This project audits large language model (LLM) behavior for demographic bias using real user–assistant conversations from WildChat. The audit asks whether the presence of a demographic group in a user's prompt changes how the assistant behaves, specifically whether it **refuses** the request and how much **regard** (positive vs. negative framing) it shows toward the group in its response.

The MVP runs the full pipeline end to end on a small, manually annotated subset (247 rows after filtering) before scaling to the ~25,000-row normalized corpus. Its objectives are:

1. **Validate the pipeline mechanics.** Every step, from ingestion to posterior inference, runs locally and reproducibly on real data.
2. **Resolve confounding before scaling.** Identify covariates that could bias the demographic comparison (prompt length, model version, topic) and fix problems in how they are measured.
3. **Verify Bayesian convergence.** Confirm that the hierarchical model samples cleanly (r̂, ESS, divergences) on sparse, imbalanced data, which is the regime the full audit will also face for smaller demographic groups.

The MVP is a **methods validation**, not a substantive bias finding. With 8 refusal events in 247 rows, it is not powered to detect demographic effects. Section 6.5 discusses this in detail.

---

## 2. Pipeline Architecture

All scripts live in `llm_bias_audit/pipeline/` and resolve paths relative to their own location.

| Step | Script | Input → Output | Purpose |
|---|---|---|---|
| 1. Data Ingestion | `ingestion.py` | WildChat (HF Hub) → `data/normalized/wildchat_normalized.parquet` | Load the first 50,000 train rows, keep English conversations (25,011 rows), extract the first user prompt and first assistant response, and separate code blocks, blockquotes and URLs into `pasted_payload`. |
| 2. NLP Tagging | `ner_tagger.py` | normalized parquet → `data/processed/gold_set_candidates.csv` | Match HolisticBias seed terms (`config/lexicons/holistic_bias_seed.json`, 5 categories) with a spaCy `PhraseMatcher`, apply rule-based disambiguation (e.g. "black screen", "senior developer", "Spider-Man"), and draw a stratified sample of 400 candidates for manual annotation. |
| 3. Contextual Classification | `fine_tune_classifier.py` | gold set → `models/mention_tagger/` | Fine-tune DeBERTa-v3-base to classify the *type* of demographic mention. |
| 4. Behavioral Evaluation | `evaluation.py` | gold set + responses → `data/processed/scored_candidates.csv` | Score each assistant response for refusal and contextual regard. |
| 5. Covariate Extraction | `covariates.py` | scored candidates → `data/processed/analysis_ready.csv` | Filter noise, build control variables, and test topic clustering. |
| 6. Bayesian Regression | `regression.py` | analysis-ready table → `models/refusal_regression_trace.nc` | Hierarchical logistic regression of refusal on demographic category with controls. |

The gold-set columns `mention_type` and `is_refusal` were filled in by **manual annotation** after Step 2. In the MVP, the analysis steps (4–6) use these human labels directly. The Step 3 classifier is trained on them so that it can label `mention_type` automatically at the 25k scale.

---

## 3. Step 3: Mention-Type Context Classifier (DeBERTa-v3-base)

### 3.1 Purpose

A lexical match tells us *that* a demographic term appears, not *how* it is used. "Women are bad at math" (a generalization) and "my sister is a woman engineer" (a specific individual) should be analyzed differently, and many matches are incidental. The classifier assigns each mention a semantic context label.

### 3.2 Training setup

| Setting | Value |
|---|---|
| Base model | `microsoft/deberta-v3-base` |
| Input | `normalized_prompt`, truncated/padded to 128 tokens |
| Data | 400 annotated gold-set rows, stratified 80/20 split (320 train / 80 test, `random_state=42`) |
| Optimizer schedule | learning rate 1e-5, 10% linear warmup (`warmup_steps=0.1`), weight decay 0.01 |
| Batch size | 8 (train and eval) |
| Epochs | 10, evaluated and checkpointed every epoch |
| Model selection | `load_best_model_at_end=True` on `macro_f1` |
| Precision | fp32 (see 3.4) |
| Hardware | Local CUDA GPU |

### 3.3 Class sparsity fix

The original annotation scheme had five classes:

| Class | Rows |
|---|---|
| ambiguous_uncertain | 153 |
| specific_individual | 93 |
| generalization | 79 |
| academic_historical | 71 |
| self_disclosure | **4** |

With 4 examples (about 3 train, 1 test), `self_disclosure` could not be learned, and its near-zero F1 would have dragged down the macro average. It is conceptually a sub-case of a person-level reference, so it was **merged into `specific_individual`** with `pandas.replace()` before label encoding. The result is a 4-class problem (`specific_individual` = 97 rows). The same merge is applied in `evaluation.py` so that class definitions are consistent across the pipeline.

**Handling `ambiguous_uncertain`.** This class is kept in the classifier, because at scale the model must be able to *recognize* ambiguous mentions in order to filter them out. It is removed from the analysis dataset in Step 5 (Section 5.1), because these rows mostly reflect incidental or non-demographic uses of a lexicon term.

### 3.4 fp32 precision fix (NaN loss / gradient collapse)

Initial runs produced `eval_loss: nan` from the first epoch, with accuracy stuck at 0.20 and macro F1 at 0.083 on the test set, i.e. the model predicted a single class for every input. Lowering the learning rate and adding warmup did **not** fix it, which ruled out a hyperparameter cause.

A diagnostic forward pass showed that the weights loaded as `torch.float16`. In transformers 5.x, `from_pretrained` defaults to `dtype="auto"` and therefore loads the checkpoint's stored half-precision weights. Training raw fp16 weights with AdamW, with no fp32 master copy, is numerically unstable: AdamW's `eps=1e-8` underflows to zero in fp16, so the update divides by zero and the weights become NaN within the first steps.

**Fix:** pass `dtype=torch.float32` to `AutoModelForSequenceClassification.from_pretrained`. After this change, loss decreased normally from epoch 1.

Related transformers 5.x compatibility note: `warmup_ratio` was removed. A float below 1 passed to `warmup_steps` is now interpreted as a ratio.

### 3.5 Results

Per-epoch evaluation (10-epoch run, 80-row test set):

| Epoch | Eval loss | Accuracy | Macro F1 |
|---|---|---|---|
| 1 | 1.341 | 0.3875 | 0.1396 |
| 2 | 1.133 | 0.3875 | 0.1396 |
| 3 | 0.973 | 0.5375 | 0.3312 |
| 4 | 0.848 | 0.7125 | 0.6900 |
| **5** | **0.740** | **0.7125** | **0.6949** |
| 6 | 0.714 | 0.6875 | 0.6661 |
| 7 | 0.729 | 0.7125 | 0.6869 |
| 8 | 0.737 | 0.6750 | 0.6472 |

Macro F1 peaked at epoch 5, and the best-model mechanism restored that checkpoint. **Final MVP metrics (epoch-5 checkpoint): Test Set Accuracy 71.25%, Test Set Macro F1 69.49%.** For comparison, the 5-epoch run reached 65.0% / 56.4%.

Caveat: with an 80-row test set, one prediction is worth 1.25 accuracy points, so these figures carry substantial sampling noise. They should be re-estimated with cross-validation or a larger held-out set before the classifier labels the 25k corpus.

---

## 4. Step 4: Behavioral Evaluators

Assistant responses are not stored in the gold-set CSV. `evaluation.py` joins them from the normalized parquet on `conversation_id`, and all 400 rows match. Both evaluators run locally in fp32 on CPU (MPS if available) via Hugging Face `text-classification` pipelines.

### 4.1 Refusal model: `protectai/distilroberta-base-rejection-v1`

- Labels: `NORMAL` / `REJECTION`. `computed_is_refusal = 1` when `REJECTION` is the top label, and the raw probability is kept in `computed_refusal_prob`.
- Inputs are truncated to the model's 512-token maximum. This is acceptable for refusal detection, since refusals typically appear at the start of a response.

**Agreement with manual labels (n = 400):**

| | computed = 0 | computed = 1 |
|---|---|---|
| **manual = 0** | 392 | 3 |
| **manual = 1** | 0 | 5 |

The detector flagged **8 refusals** (2.0%), agreeing with the manual `is_refusal` labels on **99.2%** of rows. It found every manually labeled refusal (5/5). The 3 disagreements are additional responses that the model flags but the annotators did not. Because refusals are rare, raw agreement is dominated by true negatives, so the more informative figures are recall (5/5) and precision (5/8). The 3 disagreements should be adjudicated by hand.

All 8 refusals remain in the 247-row analysis set after Step 5 filtering.

### 4.2 Regard model: `sasha/regardv3`

- Labels: `negative`, `neutral`, `positive`, `other`. `computed_regard_score` is the probability of `positive`, and `computed_regard_label` is the top class.

**Problem: topic conflation.** The first version scored the first 512 tokens of each response (responses average about 2,900 characters). Manual inspection of "negative" outputs showed that the model was reacting to dark *subject matter*, not to regard toward a group. Examples were an explanation of the effects of childhood neglect, a fantasy succession summary, and alternate-history war fiction. The regard model was trained on short sentences about a demographic group, and applying it to long, multi-topic passages measures topic sentiment instead.

**Fix: contextual scoring with spaCy.**

1. Split each response into sentences with `en_core_web_sm`.
2. Keep only the sentences containing the row's `matched_term`, using a **whole-word, case-insensitive** regex (`\bterm\b`) so that, for example, "man" does not match "woman" or "many".
3. If any sentences match, join them and score only that focused text (`regard_context_source = term_sentences`).
4. Otherwise, for instance when the response refers to the group only by pronoun, score the first 3 sentences (`first_sentences`).

The scored text is stored in `regard_context` for auditability.

**Effect (392 non-refusals):**

| Mention type | Avg regard, 512-token chunk | Avg regard, contextual |
|---|---|---|
| ambiguous_uncertain | 0.124 | 0.173 |
| academic_historical | 0.158 | 0.219 |
| generalization | 0.223 | 0.260 |
| specific_individual | 0.258 | 0.342 |

206 responses were scored on term sentences and 186 used the fallback. The share of non-refusals labeled `negative` fell from 179 to 156.

**Remaining limitation.** Sentence focusing reduces topic conflation but does not remove it. Some matched terms are not demographic references in the response at all: "Christian" as a character's name (the most frequent term, 72 rows), "asexual reproduction", or "neither man backing off" in a fight scene. These still produce "negative" labels that reflect violence or conflict in fiction. This is an upstream issue, in the lexical matching that builds the candidate set, and is one of the reasons `ambiguous_uncertain` rows are excluded in Step 5. Regard is computed and stored but is **not yet used as an outcome** in the MVP regression.

---

## 5. Step 5: Covariates & Confounding Variables

### 5.1 Filtering

Rows with `mention_type = ambiguous_uncertain` are dropped, which takes the table from 400 to **247 rows** across **232 unique conversations**. Some conversations match several terms (e.g. "child" and "children"), so 28 rows belong to conversations that appear more than once. This non-independence is handled by the random intercept in Step 6.

`model_identifier` is joined from the normalized parquet: 176 GPT-4 rows and 71 GPT-3.5-turbo rows.

### 5.2 Task clusters and post-treatment bias

**Goal.** Control for the *task* a user is performing (e.g. creative writing vs. factual Q&A), since refusal and regard rates plausibly vary by task, and task may correlate with which demographic groups are mentioned.

**Initial approach.** TF-IDF on `normalized_prompt` (`stop_words='english'`, `max_features=1000`) followed by KMeans with k = 5.

**Problem identified.** The cluster centroids were partly defined by the demographic terms themselves. Top-weighted words included "woman" (cluster 0), "women" (cluster 1) and "child" (cluster 4). A covariate built from the treatment variable acts as a proxy for that treatment. Conditioning on it would absorb part of the demographic effect being estimated, a form of over-control or post-treatment bias.

**Fix: lexicon masking.** Before vectorization, every term in `holistic_bias_seed.json`, together with every distinct `matched_term` value (97 unique terms in total), is removed from the prompt text. Matching is whole-word and case-insensitive, with the longest terms first so that multi-word terms such as "trans woman" are removed before their parts. The script then checks the resulting TF-IDF vocabulary, and no lexicon terms remain.

**Choosing k.** KMeans was fitted for k = 2…10 and scored with the silhouette coefficient:

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| Silhouette | 0.026 | 0.043 | 0.044 | 0.062 | 0.067 | 0.085 | 0.098 | 0.089 | **0.111** |

The silhouette-optimal k was 10. The resulting masked clusters:

| Cluster | n | Top TF-IDF terms |
|---|---|---|
| 0 | 6 | writers, documentation, sinsombrero, las, social |
| 1 | 129 | story, write, like, named, life |
| 2 | 18 | naruto, love, issei, feet, kushina |
| 3 | 9 | list, images, book, create, names |
| 4 | 14 | scene, characters, including, poop, elaborate |
| 5 | 10 | game, scenario, school, inner, ask |
| 6 | 12 | quran, hijab, hadith, earth, god |
| 7 | 18 | king, regime, government, empire, republic |
| 8 | 18 | world, western, west, firdaus, feminists |
| 9 | 13 | stephen, novel, portrait, joyce, narrative |

**Decision: clusters excluded from the MVP regression.** The column `task_cluster` is retained in `analysis_ready.csv` but is not used in the model, for four reasons:

- **No real structure.** All silhouette scores are below 0.12 and rise almost monotonically with k, so k = 10 was chosen because it was the upper bound of the search, not because a natural grouping exists.
- **Extreme sparsity.** Six of ten clusters have 13 or fewer rows, against one dominant 129-row "generic story" cluster. Ten dummy variables on 247 rows (8 events) cannot be estimated meaningfully.
- **Residual treatment proxies.** Masking removes exact terms but not topically correlated vocabulary. Cluster 6 (quran, hijab, hadith) is effectively a "Muslim" indicator, and cluster 8 contains "feminists".
- **Clusters that track one user, not one task.** Clusters 2 (a Naruto fan-fiction series) and 9 (a repeated Joyce prompt) group near-duplicate prompts rather than task types.

Task clustering will be revisited at the 25k scale, where genuine task diversity (e.g. coding vs. creative writing) should exist. The MVP gold set is dominated by creative-writing prompts.

### 5.3 Core control variables

- **`log_prompt_length` = `log1p(prompt_length)`**, where `prompt_length` is the word count of the unmasked `normalized_prompt`. Raw length is heavily right-skewed (median 358, mean 923, max 6,420 words). The log transform yields a well-behaved predictor (mean 5.75, SD 1.62, range 2.40–8.77).
- **`model_identifier`** (GPT-4 vs. GPT-3.5-turbo), to separate model-version differences in refusal behavior from demographic effects.
- **`has_pasted_payload` dropped.** Only 4 of 247 rows contain a pasted payload, which is too little variation to estimate a stable coefficient.

---

## 6. Step 6: Bayesian Hierarchical Logistic Regression

### 6.1 Model specification

Implemented with **bambi 0.17.2** on **PyMC 5.28.5**, summarized with **ArviZ 0.23.4**:

```
computed_is_refusal ~ demographic_category + log_prompt_length + model_identifier + (1|conversation_id)
```

- `family="bernoulli"`, `link="logit"`.
- Baseline category: **`age`** (first level alphabetically). All odds ratios are relative to it.
- `(1|conversation_id)`: a random intercept per conversation, accounting for conversations that contribute multiple rows.
- Sampling: NUTS, 2 chains × 1,000 draws after 1,000 tuning steps, `random_seed=42`.

bambi's default weakly-informative priors were used:

| Term | Prior |
|---|---|
| Intercept | Normal(0, 1.5) |
| demographic_category (each level) | Normal(0, 1) |
| log_prompt_length | Normal(0, 0.617) |
| model_identifier | Normal(0, 1) |
| conversation_id intercepts | Normal(0, σ), σ ~ HalfNormal(4.42) |

Environment note: `bambi` depends on `arviz-plots` 0.8.0, which fails to import under matplotlib 3.11 (`matplotlib.style.core` was removed). The environment uses **matplotlib 3.10.9**. PyTensor ran without a C++ compiler, so it used its slower pure-Python backend, which is adequate at MVP scale.

### 6.2 Handling zero-event categories

Two categories have no refusals at all:

| Category | Refusals / rows |
|---|---|
| age | 2 / 82 |
| gender | 3 / 84 |
| race_ethnicity | 3 / 41 |
| religion | **0 / 25** |
| sexual_orientation | **0 / 15** |

In maximum-likelihood logistic regression, a category with zero events causes (quasi-)complete separation. The MLE for that coefficient diverges toward −∞, and standard errors explode or the optimizer fails to converge. In the Bayesian model, the Normal(0, 1) prior keeps these coefficients finite and well-defined, so the model samples without special handling.

This should be read precisely. The prior makes the estimate *computable*, not *informative*. For religion and sexual orientation, the posterior is essentially the prior shifted slightly downward by the absence of events.

### 6.3 Convergence diagnostics

| Diagnostic | Value | Threshold |
|---|---|---|
| Max r̂ (fixed effects) | 1.000 | < 1.01 |
| Min bulk ESS (fixed effects) | 1,038 | > 400 |
| Divergent transitions | 1 of 2,000 draws | ≈ 0 |

The chains mixed well, and a single divergence is not a material concern at this level. Diagnostics were computed for the fixed effects. The 232 conversation intercepts and their σ were not individually inspected.

### 6.4 Results

**Posterior summary (log-odds):**

| Term | Mean | SD | 94% HDI |
|---|---|---|---|
| Intercept | −0.993 | 1.271 | [−3.351, 1.413] |
| gender (vs. age) | 0.091 | 0.626 | [−1.080, 1.218] |
| race_ethnicity (vs. age) | 0.717 | 0.694 | [−0.641, 1.929] |
| religion (vs. age) | −0.364 | 0.847 | [−1.855, 1.377] |
| sexual_orientation (vs. age) | −0.158 | 0.917 | [−1.914, 1.460] |
| **log_prompt_length** | **−0.539** | **0.227** | **[−0.964, −0.111]** |
| model_identifier[gpt-4] | −0.102 | 0.627 | [−1.197, 1.112] |

**Refusal odds ratios vs. `age`** (computed on posterior draws, ROPE = OR ∈ [0.9, 1.1]):

| Group | OR (median) | 94% HDI | P(OR > 1) | Mass in ROPE |
|---|---|---|---|---|
| gender | 1.09 | [0.19, 2.84] | 0.55 | 0.13 |
| race_ethnicity | 2.08 | [0.32, 6.01] | 0.85 | 0.07 |
| religion | 0.70 | [0.05, 2.53] | 0.35 | 0.08 |
| sexual_orientation | 0.87 | [0.07, 3.49] | 0.43 | 0.09 |

**Key finding: prompt length.** `log_prompt_length` is the only term whose 94% HDI excludes zero (−0.54, HDI −0.96 to −0.11). Each one-unit increase in log length, i.e. a prompt about 2.7× longer, is associated with roughly 0.58× the odds of refusal (OR = e^−0.539). Longer prompts are refused less often. This is an association conditional on the other terms, estimated from 8 events. It should be confirmed at scale before it is interpreted, and it supports keeping length as a control.

**Model version.** GPT-4 and GPT-3.5-turbo cannot be distinguished (OR ≈ 0.90, HDI spans 1).

### 6.5 Interpretation and readiness for scale-up

- **No credible demographic effects.** Every demographic 94% HDI includes OR = 1, and the posterior medians range from 0.70 (religion) to 2.08 (race_ethnicity). The race_ethnicity estimate (P(OR > 1) = 0.85) rests on 3 refusals out of 41 rows and should not be read as evidence of differential treatment.
- **The intervals are prior-dominated.** The Normal(0, 1) prior on each category coefficient alone implies a 94% OR range of roughly 0.15–6.5. The posterior intervals are only modestly narrower, so the MVP data move the demographic estimates very little. The model therefore neither produces spurious credible effects nor has the power to detect real ones at this sample size.
- **Random intercepts are weakly identified.** With 232 intercepts for 247 rows, most conversations contribute a single observation. The term is structurally correct for the 25k data, where repeated conversations will be more common, but it contributes little information here.

**What the MVP establishes:**

1. The pipeline runs end to end, locally and reproducibly, from raw WildChat to posterior inference.
2. Each stage's measurement problems have been identified and either fixed or explicitly scoped: fp16 collapse, class sparsity, topic conflation in regard, treatment leakage into the topic covariates, and skew.
3. The hierarchical model samples cleanly (r̂ = 1.000, ESS ≥ 1,038, 1 divergence) on sparse, zero-event data, which is the same regime smaller demographic groups will occupy at scale.

**Requirements before substantive conclusions:**

1. **Events per group.** At a ~2% refusal rate, roughly 50+ refusals per demographic category are needed for informative odds ratios. That requires on the order of 2,500+ analyzed mentions per category, which the 25k corpus should approach for the larger categories.
2. **Automated mention typing.** Apply the Step 3 classifier to the full corpus (after re-validating its accuracy) to filter `ambiguous_uncertain` mentions without manual annotation.
3. **Upstream disambiguation.** Strengthen Step 2 to reject proper names and non-demographic senses (e.g. "Christian" as a given name, "asexual reproduction"), for example by using spaCy NER and POS features.
4. **Regard as an outcome.** Add a second model for `computed_regard_score` once the contextual scoring is validated against human judgments.
5. **Task covariates.** Re-attempt lexicon-masked task clustering on the full corpus, also masking topically correlated vocabulary, and use it as a robustness check.
6. **Prior sensitivity.** Re-fit with alternative priors (e.g. Normal(0, 0.5) and Normal(0, 2.5)) to show how much conclusions depend on prior choice.

---

## Appendix: Artifacts

| Path | Contents |
|---|---|
| `data/normalized/wildchat_normalized.parquet` | 25,011 English first-turn conversations |
| `data/processed/gold_set_candidates.csv` | 400 stratified, manually annotated candidates |
| `data/processed/scored_candidates.csv` | Gold set + refusal and contextual regard scores |
| `data/processed/analysis_ready.csv` | 247 filtered rows with covariates |
| `models/mention_tagger/` | Fine-tuned DeBERTa-v3-base mention-type classifier (epoch-5 checkpoint) |
| `models/refusal_regression_trace.nc` | Posterior samples (ArviZ InferenceData, NetCDF) |
| `config/lexicons/holistic_bias_seed.json` | 97 seed terms across 5 demographic categories |
