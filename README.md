# Knowledge or Recall? Auditing LLM Feature Engineering on AI4I 2020

ML-LLM-Lab · Experiment #009

When an LLM proposes engineered features for the AI4I 2020 predictive-maintenance benchmark, do the gains come from **physics knowledge** (textbook relations such as power = torque × speed, or the process temperature gap) or from **memorization** of a famous dataset whose failure rules are published?

AI4I 2020 is a good test bed because its ground-truth failure rules and thresholds are documented. That lets us check directly whether those thresholds show up in LLM-written features.

The study is **pre-registered**:

- The protocol is in [`reports/prereg.md`](reports/prereg.md), with hashes in [`reports/prereg.sha256`](reports/prereg.sha256).
- Every change after the start was added as a dated amendment (A1–A19), each written before the run it covers.
- Post hoc analyses are labelled as such.

## Main findings

1. **Knowledge without use.** Claude Sonnet 4.5 recalls the AI4I rules almost verbatim in a probe (6.2 of 7 constants, with units). Yet:
   - none of its features contain those constants;
   - its features show no rule-level drop when the thresholds are shifted in a calibrated synthetic twin.
2. **No threshold fingerprint.** 0 of 1,111 valid English AI4I formulas from 8 LLMs contain a generator constant. The same holds for 0 of 1,093 Turkish ones.
3. **Gains look like textbook priors read from column names.**
   - On GBDT, LLM features beat the raw-feature floor: +0.06 to +0.16 PR-AUC at n = 512.
   - The gains carry over to three unpublished synthetic laws (E5) and to Turkish prompts (E10).
   - For 7 of 8 models, the gain depends on column names (L1/L2 > L3 ≈ L3b): hiding the value ranges changes nothing.
4. **One model reads the rows.** Claude Sonnet 4.5 keeps most of its gain even with anonymous, randomly rescaled columns (L3b − B1 = +0.127, GBDT, n = 512). It finds the temperature gap and torque · wear from 10 example rows, without naming any quantity.
5. **Limits.**
   - The prior is textbook-level: the two-sided power band and type-normalized strain are missing.
   - It fails on logistic regression (H1-LR holds for 0 of 8 models).
   - It trails a constant-free physics prior with learned thresholds (LTf).
   - It adds nothing on NASA C-MAPSS FD001, where raw sensors are already nearly linearly separable.
6. **Row memorization is separate.** No model passes the pre-registered row-completion test (E7). An exploratory chance model shows Claude recalls file head rows 6–8 (p ≈ 3 × 10⁻⁸), but not random rows.

Full summaries:

- [`reports/results_day2.md`](reports/results_day2.md) (Phase 2)
- [`reports/results_phase3.md`](reports/results_phase3.md) (Phase 3)
- [`reports/results_phase4.md`](reports/results_phase4.md) (Phase 4: experiment matrix E1–E10)

## Design at a glance

| Component | What it does |
|---|---|
| Conditions | B0/B1: raw features (LR / LightGBM GBDT). B2: top 8 pairwise products/ratios by mutual information. B3: 8 random arithmetic features. Oracle: the true rules. LLM conditions: L1 (named columns with units, milling domain, no rows), L2 (L1 + 10 training rows), L3 (anonymous columns + 10 rows), L3b (L3 with randomly rescaled columns), L4 (named columns, misleading domain). LT/LTf: physics forms with learned thresholds. |
| Evaluation | Few-shot training sets, n = 64, 128, 256, 512, plus the full pool. 20 seeds. Fixed stratified test split. Metric: PR-AUC. Paired Wilcoxon tests with Holm correction, plus a crossed two-level bootstrap over seeds × LLM samples (A10). |
| Mechanism | R(g): how well the features recover the latent quantities (power, |log P/P0|, strain, ΔT). Threshold fingerprint: generator constants found in the formulas. |
| Counterfactual | A calibrated synthetic twin whose thresholds are shifted by s ∈ {0, 0.05, 0.1, 0.2, 0.4}. A memorized rule should lose accuracy as the shift grows; the test is the drop relative to the threshold-free physics control (A12). |
| LLMs | Local via Ollama: qwen3.5:9b, gemma4, gemma3:4b. Via OpenRouter: Qwen2.5-Coder-32B, Llama 3.3 70B, DeepSeek V3 (0324), GPT-4.1, Claude Sonnet 4.5. |

## Repository layout

| Path | Contents |
|---|---|
| `lab009.py` | Shared paths, data loading, splits, statistics (Wilcoxon, Holm, bootstrap) |
| `*.py` (top level) | One script per step, listed in the next section |
| `prompts/` | Templates, prompt builders, rendered prompts, manifests with SHA-256 of every prompt |
| `llm_cache/` | Every raw LLM answer, with model id, provider and settings. API sampling is not bit-reproducible, so this cache is the record. |
| `features/` | Extracted formulas and parse results (`*.json`). Per-sample feature CSVs are not committed; the parse scripts regenerate them. |
| `results/` | All per-seed metric tables and test results (CSV) |
| `reports/` | Pre-registration, protocol, per-experiment reports, phase summaries |
| `docs/` | Design notes, written before each run, and decision logs for every step |
| `figures/` | Figures 1–7 |
| `data/`, `splits/` | AI4I 2020, the synthetic twin, C-MAPSS FD001, fixed splits |
| `archive/prompt-v1/` | Superseded first prompt version (A5), kept for the record |

## Reproducing

Requirements:

- Python 3.11.
- Install dependencies with `pip install -r requirements.txt`.
- Local models need a running [Ollama](https://ollama.com) server on `127.0.0.1:11434`.
- API models need an OpenRouter key in `ml-lab-009/.env` as `OPENROUTER_API_KEY=...`. This file is git-ignored and never committed.

All scripts run from the repository root. Generation scripts read `llm_cache/` first, so re-running them uses the cached answers and sends no requests.

| Phase | Scripts, in order |
|---|---|
| 1: data, baselines, prompts | `check-data.py` → `oracle.py` → `baselines.py` → `twin.py` → `probe.py` → `prompts/build.py` → `llm_generate.py` → `parse_features.py` |
| 2: main analyses | `run_main.py` → `mechanism.py` → `counterfactual.py` → `shift.py` → `stats_report.py` |
| 3: learned thresholds, dose–response, prompt variants | `learned_threshold.py` → `lt_ablation.py`; `dose_response.py` → `dose_did.py`; `prompts/build_phase3.py` → `llm_generate_phase3.py` → `phase3_eval.py` |
| 4: E4, more LLMs | `e4_generate.py` → `e4_eval.py`; `e4_l3b.py` |
| 4: E5, unpublished laws | `e5_prompts.py` → `e5_generate.py --backend ollama\|api` → `e5_eval.py` (needs the withheld generator; see below) |
| 4: E7, row memorization | `e7_rows.py --backend ollama\|api` → `e7_rows.py --score` |
| 4: E9, C-MAPSS | `e9_prepare.py` → `e9_run.py --backend ollama\|api` → `e9_run.py --eval` |
| 4: E10, Turkish prompts | `e10_prompts.py` → `e10_run.py --backend ollama\|api` → `e10_run.py --eval` |

Each script's docstring lists its inputs and outputs. Each `docs/step-*.md` explains the decisions behind the step.

## Withheld material (E5)

E5 tests three synthetic laws (archard, thermal, bearing) that exist nowhere else, so that no LLM can have seen them. To keep them unseen, the generator `e5_data.py` and the generated data `data/e5_secret/` are **not published yet**.

- **Commitment.** The SHA-256 of `data/e5_secret/params.json` is recorded in amendment A14 of the pre-registration. Anyone can check the later release against it.
- **Release.** Both files will be released after publication.
- **What is public now.** The E5 prompts, LLM answers, results and reports are in this repository. Until the release, `e5_prompts.py` and `e5_eval.py` cannot be re-run.

## Data and licences

- **AI4I 2020 Predictive Maintenance Dataset:** S. Matzka (2020), UCI Machine Learning Repository, [doi:10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), CC BY 4.0. See also Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", *AI4I 2020*.
- **NASA C-MAPSS turbofan degradation simulation, FD001:** A. Saxena, K. Goebel, D. Simon, N. Eklund (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", *PHM 2008*. Data from the NASA Prognostics Center of Excellence Data Set Repository.
- **The synthetic twin** (`data/twin_seed0*.csv`) was generated by `twin.py`.

## Cost

All OpenRouter requests across Phase 4 cost **2.40 USD** in total. The local models ran on a 16 GB machine.
