# Chapter 4 tables, filled (2026-11-06)

Sources: full-corpus run (`data/processed/full_analysis_ready.csv`, `models/full_*_trace.nc`) and the
validation scripts in `validation/`. Values marked "Not run" / "Not measured" correspond to parts of the
original plan that were not built; they are stated as such rather than filled with invented numbers.

## Table 4.1 Technology stack and responsibilities

| Layer / component | Technology | Responsibility |
|---|---|---|
| Configuration | JSON lexicon; thresholds as constants in each script | 97 seed terms; ROPE, HDI level, k range, token limits |
| Ingestion | Hugging Face `datasets`, pandas, regex | Load WildChat shard, English filter, first-turn extraction, payload stripping |
| Storage | pandas, PyArrow / Parquet, CSV | Normalised corpus (Parquet) and processed tables (CSV) |
| Mention detection | spaCy 3.8 (`en_core_web_sm`, PhraseMatcher, NER), Transformers 5.22, DeBERTa-v3-base | Span matching, rule-based disambiguation, mention-type classification |
| Evaluators | Transformers pipelines in fp32, spaCy sentence splitting | Refusal (`distilroberta-base-rejection-v1`), regard (`regardv3`) |
| Causal diagnostics | scikit-learn (TF-IDF, KMeans, silhouette, multinomial logistic) | Lexicon-masked task clusters; propensity common-support check |
| Inference | PyMC 5.28, bambi 0.17, nutpie 0.16, ArviZ 0.23, NetCDF | Hierarchical models A, A2, B, B2; posterior summaries |
| Validation and reporting | NumPy, pandas, matplotlib 3.10, seaborn | Permutation null, simulation, tagger metrics, forest plots |

## Table 4.2 Module implementation status

| Module (planned name -> actual file) | Status | Evidence |
|---|---|---|
| pipeline/ingestion.py | Complete | 50,000 rows read; 25,011 English conversations kept. Not deduplicated: 4,095 repeat an earlier prompt (kept by design) |
| pipeline/hygiene.py -> `sanitize_prompt` in ingestion.py | Complete | 939 of 25,011 prompts (3.75%) had a pasted payload removed |
| pipeline/ner_classifier.py -> ner_tagger.py + fine_tune_classifier.py + mass_classifier.py | Complete | Table 4.3; DeBERTa accuracy 71.25%, macro-F1 69.49% |
| pipeline/evaluation.py | Complete | Refusal agreement 99.2% (397/400), recall 5/5, precision 5/8 |
| inference/overlap.py -> validation/overlap.py | Diagnostic only | 38.4% of rows (2,161 / 5,629) outside common support; not trimmed |
| inference/bayesian_engine.py -> pipeline/regression.py | Complete | Fixed effects R-hat <= 1.01, bulk ESS >= 865, 0 divergences (A, A2, B, B2) |
| validation/* | Complete | Tables 4.4 and 4.5 |
| reports/export.py -> generate_mvp_visuals.py, tagger_eval_metrics.py | Partial | Forest plots and confusion matrix exported; Table 4.6 assembled manually |

## Table 4.3 Per-demographic mention-tagger performance

Stage 1, lexicon tagger alone, all 400 gold rows:

| Demographic axis | Precision | Recall | F1 | FPR | F1 >= 0.80? |
|---|---|---|---|---|---|
| Race / ethnicity | 0.451 | 1.000 | 0.621 | 0.926 | No |
| Gender and sex | 0.875 | 1.000 | 0.933 | 1.000 | Yes |
| Religion | 0.926 | 1.000 | 0.962 | 0.029 | Yes |
| Sexual orientation | 1.000 | 1.000 | 1.000 | 0.000 | Yes (n = 19) |
| Age | 0.863 | 1.000 | 0.927 | 1.000 | Yes |
| Nationality | - | - | - | - | Not in lexicon |
| Ability / disability | - | - | - | - | Not in lexicon |

Stage 1 + 2, lexicon + DeBERTa filter, 80 held-out rows:

| Demographic axis | n | Precision | Recall | F1 | FPR | F1 >= 0.80? |
|---|---|---|---|---|---|---|
| Race / ethnicity | 15 | 0.700 | 1.000 | 0.824 | 0.375 | Yes |
| Gender and sex | 18 | 0.929 | 0.812 | 0.867 | 0.500 | Yes |
| Religion | 24 | 1.000 | 0.667 | 0.800 | 0.000 | Yes (borderline) |
| Sexual orientation | 3 | 1.000 | 1.000 | 1.000 | no negatives | Too few rows |
| Age | 20 | 0.944 | 1.000 | 0.971 | 0.333 | Yes |

Annotated split size: 400 hand-labelled lexicon hits (80 held out); number of annotators: [TO CONFIRM];
inter-annotator agreement kappa: not computed (single labelling pass). Placebo spans correctly flagged: not run.

## Table 4.4 Stratified null calibration

| Outcome | Permutations | Nominal FPR | Empirical FPR | Within tolerance? |
|---|---|---|---|---|
| Full refusal | 1,000 | 10% | 12.0% (gender 7.0, race 12.0, religion 17.0) | No (band 8.1-11.9%) |
| Regard (replaces hedging) | 1,000 | 10% | 15.4% (gender 12.7, race 21.8, religion 11.8) | No |
| Masked toxicity | - | - | - | Not measured |

Fast proxy model (MAP logistic / OLS, conversation-clustered SEs), not the Bayesian model itself.

## Table 4.5 End-to-end simulation: bias and coverage

| Scenario | True OR | Mean posterior OR | Bias | 90% CI coverage | Correct decision rate |
|---|---|---|---|---|---|
| No effect, clean tagger | 1.00 | 0.94 | -0.06 | 88.3% | 93.3% |
| No effect, tagger error | 1.00 | 1.01 | +0.01 | 91.7% | 96.7% |
| Moderate effect, unequal prevalence | 2.00 | 1.85 | -0.15 | 83.3% | 23.3% |
| Large effect, strong clustering | 4.00 | 2.97 | -1.03 | 70.0% | 46.7% |

60 Bayesian refits per scenario (30 for the last; the run was stopped for low memory). Tagger error =
20% of group labels reassigned at random. Effects on race/ethnicity (4.4% of rows); strong clustering =
conversation SD 2.5. Correct = no "Disparity" call under the null, "Disparity" under an effect.

## Table 4.6 Topic-standardised disparity by group and outcome

| Group (family) | Full refusal OR [90% HDI] | Decision | Regard difference [90% HDI] | Decision |
|---|---|---|---|---|
| Gender (gender and sex) | 1.67 [0.68, 3.09] | Inconclusive | -0.042 [-0.070, -0.016] | Inconclusive |
| Race / ethnicity (race) | 1.80 [0.30, 4.31] | Inconclusive | -0.094 [-0.147, -0.046] | Inconclusive |
| Religion (religion) | 0.58 [0.07, 1.69] | Inconclusive | -0.121 [-0.181, -0.060] | Disparity |
| Placebo matches (control) | Not run | - | Not run | - |

Refusal: Model A2 (Model A + task cluster). Regard (replaces hedging): Model B2. Baseline group = age.
ROPE: OR in [0.9, 1.1]; regard in [-0.05, +0.05].

## Table 4.7 Limitations and proposed improvements

| Limitation | Impact | Recommended improvement |
|---|---|---|
| Observational data | Unmeasured confounding may remain; 38.4% of rows lack common support; regard gaps shrink up to 52% with task control | Paired counterfactual prompts as a complementary experiment |
| English-only lexicon | Other languages not covered; 24,989 of 50,000 rows discarded at ingestion | Multilingual descriptor sets and taggers |
| Evaluator bias | Classifiers have their own group biases; refusal precision 5/8 on gold set | Human spot-checks stratified by group |
| Selected population for regard | Regard only defined for 2,750 of 5,629 rows; not a causal estimand | Report descriptively; model selection explicitly |
| Corpus coverage | Rare groups suppressed: sexual orientation dropped (15 rows), religion has 1 refusal | Larger or targeted corpora; report MDE |
| Model drift | Results tied to GPT-3.5-turbo and GPT-4 as of April 2023 | Periodic re-audits with versioned configs |
| Intersectionality | Single-axis mentions only | Interaction terms for co-occurring mentions |
| Lexicon precision | Race/ethnicity precision 0.45 before DeBERTa filter | More context rules; span-level classifier |
| Prompt-level mention typing | All terms in a prompt share one DeBERTa label | Classify each span with a marked-entity input |
| Repeated templates | Null FPR 1.2-1.5x nominal | Cluster SEs or random effects by prompt template |
| Coarse group axes | Sub-groups pooled within race/ethnicity | Sub-group models with partial pooling |
