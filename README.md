# TRISTANA: Intersectionally Fair Synthetic Tabular Data with LLMs via Barycentric Transport

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LLM](https://img.shields.io/badge/LLM-Qwen%20%7C%20DeepSeek-6f42c1.svg)](#installation)

> **TRISTANA** (**T**ransport **R**epair for **I**nter**S**ectional fair **TA**bular data ge**N**er**A**tion) generates synthetic tabular
> data with a large language model that is fair for **all protected attributes jointly**, for example sex × race × age.

🚀 [Quick start](#quick-start) | 📊 [Datasets](#datasets) | 🔬 [Reproducing the experiments](#reproducing-the-experiments) | ⚙️ [Configuration](#configuration)

The paper is under review.

---

## 📰 Abstract

Synthetic tabular data is increasingly used to train models in regulated domains, where records describe people
through several protected attributes at once, and gaps between intersectional groups remain when fairness-aware
generators repair attributes one at a time. TRISTANA lets the LLM select the **resolving columns** through which
protected attributes may legitimately act, by majority vote over repeated calls, maps every other feature into a **fair space** by transporting its distribution in each
intersectional cell to the **Wasserstein barycenter** of all cells, and lets the LLM generate records in this space
through **prompts that never reveal the cell**. Because no prompt depends on the cell, the parity of the generator does
not rely on what the LLM infers. On five benchmarks with up to three protected attributes and two LLM backbones, the
generated data satisfy intersectional parity given the resolving columns up to sampling noise on four benchmarks, and
classifiers trained on them and tested on real records inherit part of it.

![TRISTANA overview](assets/overview.png)

*Overview of TRISTANA with two protected attributes S1 and S2, whose combinations form the cells s1, …, s4. (1) Plan
induction: the LLM proposes the resolving columns (here X0 becomes R) and the edges of the plan, a held-out test cuts
the edges the data do not support, and the plan graph fixes the plan order. (2) Barycentric repair maps each feature
X_j, given its context (R, X̃_<j), from its distribution in each cell to the barycenter of all cells, so records with
the same rank in their cells receive the same value. (3) Selective repair keeps the repair only for the features whose
gap between cells exceeds the noise, the gap that remains after (S1, S2) is shuffled over the rows. (4) Cell-blind LLM
calls generate the records in plan order from repaired exemplars. A PDF version is in
[assets/overview.pdf](assets/overview.pdf).*

---

## 🎯 Key ideas

- 🗳️ **Resolving columns chosen by the LLM.** The LLM, given the task and a description of every column, names the
  columns on which the outcome may justifiably depend. It is asked 5 times and a column is resolving when at least 3
  answers name it. The choice is made once per dataset (`scripts/propose_roles.py` → `roles/<dataset>.json`) and shared
  by every method and the evaluation.
- 🧭 **Plan induction.** The LLM proposes, for every column, its direct parents. Each edge u → v is tested on
  held-out data: the per-record loss rise d = L(u shuffled) − L of a predictor of v enters a one-sided paired t-test,
  and the p-values of all proposed edges are pooled in a Holm-Bonferroni correction (α = 0.05). The kept edges fix
  the order of the generation calls and the columns each call sees. The plan does not have to be causal.
- ⚖️ **Barycentric repair.** Each feature, in plan order and given its context (resolving columns and repaired
  parents), is mapped by a rank-preserving transport from its distribution in each intersectional cell to the
  barycenter of all cells. A record at the u-th quantile of its cell lands at the u-th quantile of the barycenter,
  so records of different cells with the same rank and context receive the same repaired value.
- 🎚️ **Selective repair.** For each feature, the gap is how much its distribution differs between cells at the same
  context, and the noise is the gap that remains after the protected attributes are shuffled over the rows and the
  models are refitted (largest of 5 shuffles). A feature is repaired only if its gap exceeds the noise. The noise is
  computed on training sets of at most 20,000 records; on larger ones every feature is repaired.
- 🙈 **Cell-blind LLM synthesis.** Every call that generates a feature sees only its plan parents and exemplars from
  the transported data, without protected attributes. Rows of all cells are mixed at random in every batch, so neither
  the content nor the composition of a prompt depends on the cell. The label is drawn from a model fitted on the
  resolving columns and transported features.
- 🔒 **Novelty.** Rows that copy a combination shared by fewer than five training records are regenerated or dropped.

### The first three stages in detail

![Plan induction](assets/phase1.png)

*Plan induction, with the held-out test for X3. (1) A predictor of X3 is fitted on the fit data; on the held-out
data the loss L of every record is compared with its loss after X1 or X2 is shuffled, which gives one loss rise d per
record and edge. (2) A one-sided paired t-test of H0 (the edge carries no information) against H1 turns the loss rises
of each edge into a p-value. On the right, the Holm-Bonferroni correction pools the p-values of all m proposed edges,
sorts them and keeps the edges below the first one that exceeds its bar α/(m − i + 1): X1 → X3 is kept, X2 → X3 is
cut. ([PDF](assets/phase1.pdf))*

![Barycentric repair](assets/phase2.png)

*Barycentric repair of X3 for one record r of cell s3. (a) X3 is cut at quantiles into ordered bins; r lies in b1.
(b) One bin predictor π̂(bin | c, s) is fitted on all training records. (c) Queried at the context of r for every
cell, it gives the bin probabilities of each cell; w_s is the weight of cell s, its share of the data. (d) A random
point inside b1 on the bar of s3 gives the rank U = 0.52 of r in its cell. (e) The bins of all cells at rank U are
averaged with the weights w_s and rounded: b2. (f) The repaired value is drawn at random among the training values of
b2. ([PDF](assets/phase2.pdf))*

![Gap and noise](assets/phase3.png)

*Gap and noise of X3. (a) The gap d of one record is the largest total variation distance between the bin
distributions of two cells at its context. (b) The gap δ(X3) of the feature is the 95th percentile of d over the
records. (c) The cell column is shuffled and (a), (b) are repeated, which gives a fake gap; the noise δ0(X3) is the
largest fake gap over 5 shuffles, and X3 is repaired only if δ(X3) > δ0(X3). ([PDF](assets/phase3.pdf))*

**Fairness target.** Intersectional resolved parity (IRP): for all cells s, s′ and every value r of the resolving
columns R,

$$\Delta(s,s';r)=\mathrm{TV}\big(\hat P(Y\mid do(S{=}s,R{=}r)),\ \hat P(Y\mid do(S{=}s',R{=}r))\big)=0 .$$

---

## 📁 Project structure

```
.
├── tristana/                   # the method and the evaluation
│   ├── data.py                 # processed datasets, column roles, 70/30 splits stratified by label and cell
│   ├── plan.py                 # Stage 1: LLM role and edge proposals, edges tested on held-out data
│   ├── repair.py               # Stages 2-3: sequential barycentric repair, selective repair
│   ├── synth.py                # Stage 4: cell-blind fair-space LLM synthesis, label model, novelty step
│   ├── pipeline.py             # end-to-end steps shared by the run scripts
│   ├── evaluate.py             # TSTR utility, multi-attribute group fairness, individual fairness, data quality
│   ├── llm.py                  # OpenAI-compatible client (Alibaba Cloud Model Studio) with caching and retries
│   ├── mock.py                 # offline stand-in for the LLM (tests only)
│   └── util.py
├── scripts/
│   ├── prepare_data.py         # raw files -> data/processed/<dataset>/data.csv
│   ├── download_acs.py         # ACS Income (California, 2018) with folktables
│   ├── check_api.py            # one call per backbone
│   ├── propose_roles.py        # Stage 1a: the LLM selects the resolving columns -> roles/<dataset>.json
│   ├── run_tristana.py             # TRISTANA for one dataset, backbone, seeds and budgets
│   ├── run_baseline.py         # CTGAN, TabFairGAN, GReaT, Curated LLM, TabGen-ICL
│   ├── run_synthcity.py        # TabDDPM (and DECAF) with synthcity, separate environment
│   ├── run_senna.py            # SENNA from the authors' repository
│   ├── export_splits.py        # write the TRISTANA splits for external baselines
│   ├── eval_external.py        # evaluate external synthetic data, or the real training data (Original)
│   ├── make_attr_tables.py     # main result tables (every metric, every attribute set)
│   ├── make_extra.py           # data quality, traditional classifiers, cost, summary of all means
│   ├── paired_tests.py         # Wilcoxon signed-rank tests with Holm correction
│   ├── generator_parity.py     # IRP of the generated labels against the permutation null
│   ├── repair_diagnostics.py   # cell AUC of raw and transported features on held-out records
│   └── make_tsne.py            # joint t-SNE of the real data and every generator, cell AUC
├── tests/                      # offline sanity check of the repair on a toy dataset
├── data/
│   ├── raw/                    # source files
│   └── processed/              # one data.csv per dataset
├── assets/                     # figures of this README
├── figures/                    # result figures of the paper: t-SNE per dataset and the Adult walk-through
├── outputs/                    # synthetic data of the reported runs, outputs/<dataset>/<method>/.../seed<s>.csv
├── config.yaml                 # backbones, hyperparameters, protected attributes, label and outcomes per dataset
├── roles/                      # resolving columns selected by the LLM, one JSON per dataset
├── run_tristana.sh             # TRISTANA runs of the paper (seeds 0-2)
├── run_baselines_cpu.sh        # CTGAN, TabFairGAN, GReaT
├── run_baselines_llm.sh        # Curated LLM, TabGen-ICL
└── requirements.txt
```

Tracked results: `figures/` and the synthetic data of the runs reported in the paper in `outputs/`, that is
`TRISTANA-Q-v5/eps0.0` and `TRISTANA-D-v5/eps0.0` (selective repair, 3,000 records, seeds 0 to 2) and the seven
baselines (`CTGAN`, `TabDDPM`, `GReaT`, `CLLM` for Curated LLM, `TabGen-ICL`, `TabFairGAN`, and `SENNA` for seed 0)
on the five benchmarks. Created at run time and not tracked: `cache/` (LLM responses), `results/` (metrics, plans,
fitted maps), the other runs in `outputs/`, `tables/`, `logs/`, `models/`, `checkpoints/`.

---

## 🛠️ Installation

```bash
pip install -r requirements.txt
cp .env.example .env          # fill in TOKEN_PLAN_API_KEY (or the pay-as-you-go keys)
python scripts/check_api.py   # one call to each backbone
```

The two backbones are served by Alibaba Cloud Model Studio through its OpenAI-compatible endpoint, with JSON mode and
thinking disabled. They are declared in `config.yaml` (`llm.models`).

| Variant | Backbone |
|---|---|
| TRISTANA-Q | `qwen3.8-flash` |
| TRISTANA-D | `deepseek-v4.1-flash` |

Every LLM response is cached in `cache/llm/`, so an interrupted run resumes without paying again for finished calls.
Everything except the LLM calls runs on CPU.

---

## 🚀 Quick start

Offline check, no API key needed:

```bash
python tests/make_toy.py                       # toy dataset with known structure
python -m pytest tests -q                      # the repair removes the cell information beyond R
python scripts/run_tristana.py --dataset toy --model Q --mock --seeds 0 --budgets 0.0 \
    --variant v5 --label-mode model --gate --n-syn 300
```

The toy data fix their resolving column in `config.yaml`, since the fake LLM cannot choose one.

One real run (German credit, backbone Q, seed 0):

```bash
python scripts/propose_roles.py --dataset german     # the LLM selects R once -> roles/german.json
python scripts/run_tristana.py --dataset german --model Q --seeds 0 --budgets 0.0 \
    --variant v5 --label-mode model --gate --n-syn 3000
```

- Resolving columns with the votes and reasons of the LLM: `roles/german.json`
- Synthetic data: `outputs/german/TRISTANA-Q-v5/eps0.0/seed0.csv`
- Metrics: `results/german/TRISTANA-Q-v5/eps0.0/seed0.json`
- Plan, repair levels and fitted maps: `results/german/TRISTANA-Q/plan_Q_seed0.json`, `results/german/TRISTANA-Q-v5/repair_seed0.json`, `.../maps/seed0.pkl`

The flags select the configuration evaluated in the paper. `--label-mode model` draws the label from the label model
fitted on the resolving columns and transported features, `--gate` enables the gap-versus-noise rule of selective
repair, and `--variant v5` names the result folder (`TRISTANA-Q-v5`). The code also accepts a positive budget, e.g.
`--budgets 0.05`, which leaves the features with the largest utility cost per unit of gap partially unrepaired. This
option is not used in the paper.

---

## 📊 Datasets

| Dataset | Records | Protected attributes | Cells | Label (positive) |
|---|---|---|---|---|
| `adult` | 45,222 | sex, race, age | 12 | income > 50K |
| `acs_income` | 195,665 | sex, race, age | 12 | income > 50K |
| `compas` | 6,172 | sex, race, age | 12 | no recidivism |
| `german` | 1,000 | sex, age | 4 | good credit risk |
| `credit_scoring` | 8,755 | sex, age | 4 | class label 1 |

Age is binned (30/50 years on Adult and ACS Income, 25/45 on COMPAS, 25 on German credit, 36 on Credit scoring) and
race is binarized. On Credit scoring, two columns that almost determine the label are outcome columns: they are
generated but never used for prediction. Protected attributes, label and outcome columns are set per dataset in
`config.yaml`. The resolving columns R are not set by hand: `resolving: llm` tells every script to read the columns
that the LLM selected in `roles/<dataset>.json`, written by `scripts/propose_roles.py`. Which columns may justify an
outcome gap remains a normative choice, and the file records the votes and the reason the LLM gives for each column,
so the choice can be inspected or overridden with an explicit list in `config.yaml`.

The processed files are in `data/processed/`. To rebuild them:

```bash
python scripts/download_acs.py --state CA --year 2018    # needs folktables
python scripts/prepare_data.py --dataset all
```

Sources: Adult and German credit (UCI), COMPAS (ProPublica), ACS Income (folktables), Credit scoring (as in the
[SENNA repository](https://github.com/chucunhong/senna)).

---

## 🔬 Reproducing the experiments

Every method is trained on the same 70/30 split of each seed (0, 1, 2), stratified by label and cell, generates 3,000
records, and is evaluated by the same code.

### 1. TRISTANA

```bash
./run_tristana.sh Q german compas credit_scoring adult acs_income
./run_tristana.sh D german compas credit_scoring adult acs_income
```

`run_tristana.sh` first lets the LLM select the resolving columns of each dataset (skipped when `roles/<dataset>.json`
exists), so that the baselines, which run the same step, are evaluated with the same R. Finished seeds are skipped, so a
stopped queue resumes where it left off. Logs go to `logs/`.

### 2. Baselines

```bash
# reference: classifier trained on the real training split
python scripts/eval_external.py --dataset <ds> --method Original

# CTGAN, TabFairGAN, GReaT (CPU) and Curated LLM, TabGen-ICL (backbone qwen3.8-flash)
./run_baselines_cpu.sh
./run_baselines_llm.sh
```

**TabDDPM** uses synthcity, whose pinned dependencies need a separate environment:

```bash
python -m venv .venv_sc && .venv_sc/Scripts/pip install synthcity     # .venv_sc/bin/pip on Linux and macOS
.venv_sc/Scripts/python scripts/run_synthcity.py --method TabDDPM --dataset <ds>
python scripts/eval_external.py --dataset <ds> --method TabDDPM --dir outputs/<ds>/TabDDPM
```

**SENNA** imports the model code of the authors' repository unchanged:

```bash
git clone https://github.com/chucunhong/senna external/senna     # or set SENNA_DIR
python scripts/run_senna.py --dataset <ds> --seeds 0
```

The settings of every baseline, and the changes needed to run them under this protocol, are listed in the docstrings
of `scripts/run_baseline.py`, `scripts/run_synthcity.py` and `scripts/run_senna.py`. Any other generator can be
evaluated by writing `outputs/<ds>/<METHOD>/seed<s>.csv` from the splits of `scripts/export_splits.py` and running
`scripts/eval_external.py`.

### 3. Tables and figures

```bash
python scripts/make_attr_tables.py      # tables/attr_<ds>.tex: utility, CSP_R and 7 metrics x every attribute set
python scripts/make_extra.py            # data quality, DT/NB/MLP/kNN, cost, tables/summary.json
python scripts/paired_tests.py          # TRISTANA-Q against every baseline over (dataset, seed) pairs
python scripts/generator_parity.py      # IRP of the generated labels, permutation null, novelty share rho
python scripts/repair_diagnostics.py --dataset adult --model Q
python scripts/make_tsne.py --jobs 6    # figures/tsne_<ds>.pdf, results/tsne_all_cell_auc.json
```

---

## ⚖️ Evaluation

**Protocol.** Train on synthetic, test on real (TSTR). A classifier is trained on the resolving columns and features of
the synthetic data, without protected attributes, and tested on the held-out real split that no generator sees. The
main classifier is XGBoost. Decision tree, Gaussian naive Bayes, MLP and kNN (k = 5) use the settings of the SENNA
evaluation.

**Multi-attribute fairness.** For every nonempty subset A of the protected attributes (7 subsets with three attributes,
3 with two), groups are the joint values held by at least ten test records, and the disparity is the largest pairwise
gap

$$M_A=\max_{g,g'\in\mathcal G_A}\lvert m(g)-m(g')\rvert$$

for statistical parity (SP), equal opportunity (EO), predictive equality (PE), predictive parity (PP), treatment
equality (TE), equalized odds (EOd) and ABROCA. The conditional statistical parity given the resolving columns is

$$\mathrm{CSP}_R=\sum_r P(R{=}r)\max_{s,s'}\lvert P(\hat Y{=}1\mid s,r)-P(\hat Y{=}1\mid s',r)\rvert .$$

Individual fairness is measured by the Theil index. Utility is AUC, balanced accuracy and accuracy.

**Reading the numbers.**
- The largest gap over many small cells is positive even for predictions that ignore the cell. Compare SP over all
  cells and CSP_R with the **null floor** (the same metric with the cells of the test records permuted), not with 0.
- A small gap matters only if the classifier separates the classes. Methods with a balanced accuracy below 0.6 on a
  dataset are not ranked.

**Data quality.** Density and Coverage, distance to the closest training record (DCR), the share of exact copies of
training records (Copy), and of copies of combinations shared by fewer than five training records (Rare).

---

## 📈 Main results

- **Generator.** On Adult, ACS Income, Credit scoring and German credit, CSP_R of the labels generated by TRISTANA-Q
  exceeds its permutation null by 0.005 to 0.027, within sampling noise, against 0.06 to 0.44 in the real data.
  COMPAS is the exception, because the novelty step regenerates more than half of the records of some cells.
- **Classifiers on real records.** On ACS Income CSP_R falls from 0.38 (real data) to 0.23 for both backbones. On Adult
  the gap over the twelve cells falls from 0.32 to 0.26, the smallest among generators of comparable utility, at a
  cost of 0.01 to 0.03 AUC against the best LLM baseline. The transfer is incomplete because the real test features
  still carry the protected attributes through proxies.
- **Privacy.** No record of TRISTANA copies a rare training combination.

---

## ⚙️ Configuration

Main settings in `config.yaml` (`experiment` and `llm`):

| Parameter | Value | Meaning |
|---|---|---|
| `batch_size` | 50 | rows per generation call |
| `n_neighbors` | 10 | exemplar candidates per row (Gower distance on transported records) |
| `lambda_cell` | 0.3 | cells are drawn from (1 − λ)·p̂(s) + λ/\|C\| |
| `bins` | 16 | ordered bins per feature in the repair |
| `n_folds` | 3 | cross-fitting folds of the conditional bin models |
| `copy_min_count` | 5 | a row may not reproduce a combination shared by fewer training records |
| `novelty_rounds` | 4 | regeneration rounds before a copying row is dropped |
| `roles_calls`, `roles_model` | 5, Q | LLM calls that select the resolving columns (majority vote) and their backbone |
| `temperature_roles`, `temperature_edges` | 0.7, 0.0 | decoding of the role and edge proposals |
| `edge_tau` | 0.05 | level α of the Holm-Bonferroni correction of the edge tests |
| `temperature_gen`, `top_p_gen` | 0.9, 0.95 | decoding of the generation calls |
| `max_workers` | 20 | concurrent LLM calls |

Generation of 1,000 records takes 120 to 250 LLM calls, 0.36 to 1.30 million prompt tokens and 0.4 to 2.9 minutes with
20 concurrent calls.

---

## 📚 Citation

The paper is under review. A citation entry will be added here after publication.

## 🙏 Acknowledgements

The baselines use [ctgan](https://github.com/sdv-dev/CTGAN), [tabfairgan](https://pypi.org/project/tabfairgan/),
[be-great](https://github.com/kathrinse/be_great), [synthcity](https://github.com/vanderschaarlab/synthcity) and the
[SENNA repository](https://github.com/chucunhong/senna). ACS Income is loaded with
[folktables](https://github.com/socialfoundations/folktables).
