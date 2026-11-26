# ML Lab #009 · Phase 0.1 · In-depth literature check

**Date:** 24 November 2026
**Plan step:** Implementation Plan §3, Step 0.1 (guide §3.5, §15.3, §17)
**Decision:** **CONTINUE.** Neither of the two closest works answers "yes" to all three questions; both answer "no" to question 2 (measuring memorization with a rule-modified copy).

---

## 1. Stop/continue decision

Checkpoint: if all three questions are "yes", no contribution remains and #009 stops.

| Question | TabGen (NeurIPS 2026) | From Residuals to Reasons (arXiv 2605.22897v2) |
|---|---|---|
| 1. Do they use a well-known dataset? | **Partly yes** | **Yes** |
| 2. Do they measure memorization with a rule-modified copy? | **No** | **No** |
| 3. Do they anonymize names? | **Yes** | **Yes** |

Conclusion: the original angle stands, but it is narrower than the guide assumed. The guide described TabGen as "synthetic only, excludes memorization by design"; the full text shows that TabGen also runs a named/anonymous comparison on 13 real datasets. So **anonymization (L3) is now present in both works and cannot count as a contribution on its own.** The remaining distinguishing element is measuring the memorization share with a threshold-shifted twin.

---

## 2. Paper cards

### 2.1 TabGen

- **Citation:** Surkov, Pushak, Ahuja, Pires, Kermarrec, Hilloulin, Patra, Hong. "Are LLMs Good at Feature Engineering? Evidence from a Controlled Synthetic Benchmark." NeurIPS 2026, Evaluations and Datasets Track (poster 139570). EPFL + Oracle.
- **Access:** https://openreview.net/forum?id=HuY0OF2zX6 · code: https://github.com/surkovv/TabGen · data: https://huggingface.co/datasets/surokpro2/TabGen/
- **Reading depth:** full text (43 pages; main text + relevant appendices A.4, A.5, A.8, G).

**What it does.** Generates synthetic, timestamped binary classification data with tunable inter-row dependence and drift. Each dataset has two views: the observable table the learner sees, and a true-mechanism table containing the features that generate the target. A CatBoost score on the latter serves as the ceiling. 99 synthetic datasets (63 without drift, 36 with drift) + 13 real datasets.

**Three questions.**

1. *Well-known dataset:* Partly yes. The main benchmark is synthetic. In addition there are 13 real classification tasks from the Drift-TabPFN package (§4.1, §5.3, Appendix G), including very well-known UCI/OpenML sets such as Heart Disease, Diabetes (Pima), Electricity, Ames Housing and Airlines Delay. These sets are used as an external-validity check, not to measure memorization; their mechanisms are also unknown.
2. *Rule-modified copy:* No. Contamination is reduced by design: anonymous column names and data that can be regenerated with new seeds (§1, §6). The original of a dataset is not compared with a copy whose rules were changed; no number is given for the memorization share.
3. *Name anonymization:* Yes, at two levels. (a) TabGen columns are anonymous by design (t, num_1, cat_3). (b) A paired named / anonymous (x000, x001, …) comparison on the 13 real datasets (Appendix A.5, Table 2).

**Findings that matter for #009.**

- Going from named to anonymous, CAAFE drops from above No-FE to below it (with the domain indicator 0.660 → 0.645; No-FE 0.651). Analyze&Act is almost unaffected (0.675 → 0.669). The authors interpret this not as memorization but as "exploiting semantic metadata".
- Under drift all LLM methods degrade and most fall below No-FE (feature-level overfitting).
- LLM-induced variance is clearly larger than the downstream model's seed variance. They use 3 runs per dataset.
- Normalized accuracy: No-FE = 0, true-mechanism view = 1. Same idea as our "ratio to oracle".
- Appendix A.8 (gameability): when the mechanism family is given as a hint, Codex normalized accuracy rises to 0.98 (no drift) and 0.84 (drift). So if information leaks, the benchmark is solved; the official evaluation is hint-free.
- Models used: GPT-5-mini (main), GPT-5, Gemini Flash 2.5. The authors leave small open models as an open question (§6).
- Methods: CAAFE, Codex, Analyze&Act (their own proposal), LLM-FE, Featuretools, Chronos-2. All are multi-turn / code-executing workflows.
- Limitations they state themselves: only concept drift (seasonal, piecewise); no covariate shift. Also, anonymous names may make methods whose strength lies in semantic metadata look weaker than they are.
- Mechanism recovery is measured only through downstream accuracy; I did not see a direct similarity measure between a proposed feature and a latent quantity (based on a text search; not verified line by line).

### 2.2 From Residuals to Reasons (MARICL)

- **Citation:** Rezaei, Krishnan. "From Residuals to Reasons: LLM-Guided Mechanism Hypotheses from Tabular Data." arXiv 2605.22897v2, 6 November 2026. Toronto / Vector Institute.
- **Access:** https://arxiv.org/abs/2605.22897 · code: https://github.com/MrRezaeiUofT/Multi_Agent_Residual_In_Context_Learning
- **Reading depth:** full text (32 pages; main text + Appendices E, J, M).
- **Correction:** the guide gives the title as "…Mechanism Inference…"; in v2 it is "…Mechanism **Hypotheses**…".

**What it does.** Residual correction, not feature engineering. A base model (linear or XGBoost) is fitted; LLM agents read high-residual examples and answer "what is the base model missing" with an executable correction formula, which is refined through multi-turn textual critique. 8 real + 1 synthetic benchmark.

**Three questions.**

1. *Well-known dataset:* Yes. California Housing, Adult Income, Diabetes, Bike Sharing, Zoo (all very well known), plus Cell-Free Protein, Enzyme Activity, High School. No AI4I.
2. *Rule-modified copy:* No. It answers "reasoning or recall" with synthetic data generated from scratch from functions no model has seen (§4.2, Appendix E; N=1,000, d=6, only 2 seeds completed). Generating rules are not changed in any of the well-known sets. The closest controls are target shuffling and feature-name permutation (Appendix M); these are negative controls, not rule shifts.
3. *Name anonymization:* Yes (Appendix J). With feat_0…feat_d, 67–69% of the gain is retained on Cell-Free Protein and Diabetes. When the domain prompt, names and the strong model are all removed together (Llama-3-8B), about half remains.

**Findings that matter for #009.**

- "The share of the gain due to prior knowledge" is already reported as a ratio: G_anon / G_full. This is the share of domain prior knowledge, not memorization of a specific dataset's published rules.
- Feature-name permutation (wrong names): R² 0.487, below the anonymous condition (0.571). In 3 of 5 seeds the LLM tells a mechanism story inconsistent with the true features. So wrong names are more harmful than no names.
- It produces no gain on a shuffled target (ΔR² ≈ +0.02); when allowed to say "there is no structure", it declines in 4 of 5 seeds.
- Models: Claude Opus 5.5 (on the synthetic benchmark), Llama-3-8B in the ablation.

### 2.3 Paper reviewed by mistake: TabGen-ICL

Fang et al., "TabGen-ICL: Residual-Aware In-Context Example Selection for Tabular Data Generation", Findings of ACL 2025 (arXiv 2502.16414). Unrelated apart from the similar name: the topic is synthetic table generation. Three questions: well-known dataset yes (Adult, California Housing, Default, Magic, Shoppers), the other two no. The only usable note: Figure 1(a), which shows that given only the table header the LLM can plausibly generate California Housing coordinates, can be cited in the E7 (row-level memorization) discussion as an example of the influence of the pre-training distribution.

---

## 3. Comparison table (for the Related Work section)

| Dimension | TabGen | From Residuals to Reasons | This work (#009) |
|---|---|---|---|
| Task | Feature engineering (multi-turn, code-executing agents) | Correction formula for the base model's residual | Feature engineering (single shot, formula proposal, safe parsing with sympy) |
| Main data | Newly generated synthetic (99 sets) | 8 real + 1 new synthetic | A single well-known benchmark with published rules: AI4I 2020 |
| Is the true mechanism known? | Yes (in synthetic) | Yes (synthetic only) | Yes, in the well-known dataset itself |
| Approach to memorization | Reduces by design (anonymous names, new seeds) | Excludes by design (unseen functions) | **Measures it:** the difference between the original and a threshold-shifted twin |
| Rule-modified copy | None | None | Yes; several shift sizes (dose–response) |
| Contamination probe | None | None | Yes (Question A explicit, Question B implicit; 0–7 threshold count) |
| Threshold fingerprint | None | None | Yes |
| Name anonymization | Yes (by design + paired on 13 real sets) | Yes (on 2 sets) | Yes (L3); **not new, a replication** |
| Misleading names / domain | None | Yes (name permutation) | Yes (L4, misleading domain); close |
| Mechanism recovery measure | Indirect (normalized accuracy) | Inspection of formula form + human/LLM judge | Direct: R = max \|Spearman(f, g)\|, relative to B3 |
| Ceiling | CatBoost on the true-mechanism view | — | Oracle (hinge features) |
| Shift | Concept drift (seasonal, piecewise) | Transfer across plates | Sub-population shift (L+M → H) |
| Data regime | Full data, time-ordered | Full data | Few labels (n = 64…512), learning curve |
| LLM | GPT-5-mini, GPT-5, Gemini Flash 2.5 | Claude Opus 5.5, Llama-3-8B | Qwen2.5-Coder-7B (local, 4-bit); multiple LLMs in E3 |
| Domain | General | Mostly biochemistry | Predictive maintenance / physics |

**One-sentence positioning:** Prior work either keeps memorization out by generating new data or measures the share of domain prior knowledge by hiding names; this work directly measures how much of a reported feature-engineering gain is memorization specific to a well-known benchmark, by shifting the rules of a benchmark whose rules are published.

---

## 4. Consequences for the protocol and pre-registration

1. **H3 must be reframed.** The result "R drops under anonymization but not to zero" has already been observed in both works (with different measures). Write H3 not as a new finding but as a replication on AI4I; move the main claim to the shifted twin (Steps 2.3, 3.2).
2. **L4 requires a citation.** The misleading-domain condition is close to MARICL's name-permutation control. Their finding (wrong names < anonymous) can be written into the pre-registration as the expectation L4 < L3.
3. **Citation and distinction for H4.** TabGen showed that LLM features fall below No-FE under drift, but only under concept drift, and it states that covariate shift is out of scope. Position H4 as "the same question, under sub-population shift and with physical features". TabGen's finding makes the opposite of H4 (physical features may also degrade) plausible; write it as a two-sided test.
4. **Define the ratio to oracle the same way as TabGen's normalized accuracy** (B0 = 0, oracle = 1) so the two are comparable. The metric stays PR-AUC.
5. **The memorization-share metric must be clearly separated from G_anon/G_full.** Proposal: (normalized gain on the original twin − normalized gain on the shifted twin) / normalized gain on the original twin. The anonymization ratio is reported in a separate column as the "share of domain prior knowledge"; both go side by side into Table 1.
6. **The decision to use 5 LLM samples is supported.** TabGen shows that LLM variance exceeds seed variance and uses 3 runs. The hierarchical bootstrap plan (Step 2.5) is appropriate.
7. **Small open models are a gap.** TabGen leaves this as an open question; the Qwen2.5-Coder-7B result can be mentioned in the contribution list.
8. **Optional new condition: hinted upper bound.** As in TabGen A.8, a condition in which the rules are given explicitly (L5) provides a "full memorization" ceiling and anchors the dose–response figure at both ends. If added, it must be written into the pre-registration.
9. **E5 (new-law data) should now be described as "the TabGen/MARICL approach";** the originality is not in E5 but in running the same protocol side by side on well-known and new data.
10. **Guide corrections:** MARICL title (Inference → Hypotheses); the TabGen row should add "13 real datasets + named/anonymous comparison".

---

## 5. Additional searches (last 12 months and nearby)

Searches: "LLM feature engineering memorization", "tabular benchmark contamination", "counterfactual benchmark LLM", "AI4I 2020 + LLM feature engineering". **The items below were seen only at abstract / search-snippet level; full texts were not read.**

| Work | What it does (abstract level) | Relation to #009 |
|---|---|---|
| Bordt et al., "Elephants Never Forget" (arXiv 2404.06209, COLM 2024) | Presents well-known tabular sets to the LLM in four forms (original, perturbed, task, statistical) and compares few-shot prediction performance | **Closest methodological predecessor.** It perturbs values/format, not the generating rules; the task is prediction, not feature engineering. Already in the guide (E7). The definition of "perturbed" in the full text must be read. |
| "When LLMs Know the Table" (arXiv 2510.20351, Oct 2025) | Dataset-level contamination assessment framework for tabular datasets (multiple-choice dual task + statistical test) | Comparison point for our probe design (Question A/B); cite in Step 1.4. |
| "The Table Says Otherwise" / ContraTable (arXiv 2606.23667, Jun 2026) | Paired original–counterfactual databases that keep the schema and change selected values; does the LLM follow the table or its prior knowledge? | The table-QA counterpart of the paired original/counterfactual design. Different task, related idea; cite. |
| "Probing Memorization of Tabular In-Context Learning" (arXiv 2606.31208, Jun 2026) | Probing framework separating context-based prediction from parametric memorization in tabular ICL | Related to E7; low priority. |
| LATTEArena (arXiv 2606.09004, Jun 2026) | Evaluation framework for LLM-based tabular feature engineering, component-level ablation | Should be mentioned in Related Work; check whether it has a memorization dimension. |
| LLM-FE (arXiv 2503.14434) §5.4 | Addresses memorization by experimenting on datasets verified to be absent from pre-training | Another example of the "exclusion" family; already in the guide. |
| Küken et al. (arXiv 2410.17787) | Tests dataset memorization with the Bordt tests before feature engineering | Already in the guide (rationale for B3); also cite in the probe step. |

No work was found that performs LLM feature engineering or memorization measurement on AI4I 2020. This means none was found, not that none exists; repeat before submission.

---

## 6. Open items

- [ ] Full text of Bordt et al.: the exact definition of the "perturbed" condition and how it differs from our shifted twin (the most serious "this has already been done" risk lies here).
- [ ] Full texts of LATTEArena and arXiv 2510.20351: their memorization/contamination sections.
- [ ] Line-by-line verification that TabGen has no direct feature-matching measure (Appendices B, C).
- [ ] Repeat the searches before submission (especially NeurIPS 2026 and ICLR 2027 submissions).
- [ ] Carry the items in Section 4 into `reports/prereg.md` (Step 0.4).
