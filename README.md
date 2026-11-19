# ASHE: Intersectionally Fair Synthetic Tabular Data with LLMs via Barycentric Transport

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LLM](https://img.shields.io/badge/LLM-Qwen%20%7C%20DeepSeek-6f42c1.svg)](#installation)

> **ASHE** (b**A**rycentric tran**S**port for intersectionally fair LLM synt**HE**sis) generates synthetic tabular
> data with a large language model that is fair for **all protected attributes jointly**, for example sex × race × age.

🚀 [Quick start](#quick-start) | 📊 [Datasets](#datasets) | 🔬 [Reproducing the experiments](#reproducing-the-experiments) | ⚙️ [Configuration](#configuration)

The paper is under review.

---

## 📰 Abstract

Synthetic tabular data is increasingly used to train models in regulated domains, where records describe people
through several protected attributes at once, and gaps between intersectional groups remain when fairness-aware
generators repair attributes one at a time. ASHE fixes **resolving columns** through which protected attributes may
legitimately act, maps every other feature into a **fair space** by transporting its distribution in each
intersectional cell to the **Wasserstein barycenter** of all cells, and lets the LLM generate records in this space
through **prompts that never reveal the cell**. Because no prompt depends on the cell, the parity of the generator does
not rely on what the LLM infers. On five benchmarks with up to three protected attributes and two LLM backbones, the
generated data satisfy intersectional parity given the resolving columns up to sampling noise on four benchmarks, and
classifiers trained on them and tested on real records inherit part of it.

![ASHE pipeline](assets/ashe_pipeline.png)

---

## 🎯 Key ideas

- 🧭 **Plan induction.** The LLM proposes, for every column, its direct parents. An edge is kept only if a held-out
  permutation test confirms it (one-sided paired test, Holm correction). The resulting plan fixes the order of the
  generation calls and the columns each call sees. It does not have to be causal.
- ⚖️ **Barycentric repair.** Each feature, in plan order and given its context (resolving columns and repaired
  parents), is mapped by a rank-preserving transport from its distribution in each intersectional cell to the
  barycenter of all cells. Someone at the 80th percentile of their cell lands at the 80th percentile of the barycenter.
- 🎚️ **Budgeted partial repair.** A repair level per feature is chosen by a continuous knapsack that trades utility
  cost against disparity under a budget ε. A significance gate leaves features unrepaired when their disparity is not
  distinguishable from a permutation null. The paper uses ε = 0 (full repair).
- 🙈 **Cell-blind LLM synthesis.** Every call that generates a feature sees only its plan parents and exemplars from
  the transported data, without protected attributes. Rows of all cells are mixed at random in every batch, so neither
  the content nor the composition of a prompt depends on the cell. The label is drawn from a model fitted on the
  resolving columns and transported features.
- 🔒 **Novelty.** Rows that copy a combination shared by fewer than five training records are regenerated or dropped.

**Fairness target.** Intersectional resolved parity (IRP): for all cells s, s′ and every value r of the resolving
columns R,

$$\Delta(s,s';r)=\mathrm{TV}\big(\hat P(Y\mid do(S{=}s,R{=}r)),\ \hat P(Y\mid do(S{=}s',R{=}r))\big)=0 .$$

---

## 📁 Project structure

```
.
├── ashe_exp/                   # the method and the evaluation
│   ├── data.py                 # processed datasets, column roles, 70/30 splits stratified by label and cell
│   ├── plan.py                 # Stage 1: LLM edge proposals tested on held-out data
│   ├── repair.py               # Stages 2-3: sequential barycentric repair, budgeted partial repair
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
│   ├── run_ashe.py             # ASHE for one dataset, backbone, seeds and budgets
│   ├── run_baseline.py         # CTGAN, TabFairGAN, GReaT, Curated LLM, TabGen-ICL
│   ├── run_synthcity.py        # TabDDPM (and DECAF) with synthcity, separate environment
│   ├── run_senna.py            # SENNA from the authors' repository
│   ├── export_splits.py        # write the ASHE splits for external baselines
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
├── config.yaml                 # backbones, hyperparameters, column roles of every dataset
├── run_ashe.sh                 # ASHE runs of the paper (seeds 0-2)
├── run_baselines_cpu.sh        # CTGAN, TabFairGAN, GReaT
├── run_baselines_llm.sh        # Curated LLM, TabGen-ICL
└── requirements.txt
```

Created at run time and not tracked: `cache/` (LLM responses), `results/` (metrics, plans, fitted maps), `outputs/`
(synthetic data), `tables/`, `figures/`, `logs/`, `models/`, `checkpoints/`.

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
| ASHE-Q | `qwen3.8-flash` |
| ASHE-D | `deepseek-v4.1-flash` |

Every LLM response is cached in `cache/llm/`, so an interrupted run resumes without paying again for finished calls.
Everything except the LLM calls runs on CPU.

---

## 🚀 Quick start

Offline check, no API key needed:

```bash
python tests/make_toy.py                       # toy dataset with known structure
python -m pytest tests -q                      # the repair removes the cell information beyond R
python scripts/run_ashe.py --dataset toy --model Q --mock --seeds 0 --budgets 0.0 \
    --variant v5 --label-mode model --gate --n-syn 300
```

One real run (German credit, backbone Q, seed 0):

```bash
python scripts/run_ashe.py --dataset german --model Q --seeds 0 --budgets 0.0 \
    --variant v5 --label-mode model --gate --n-syn 3000
```

- Synthetic data: `outputs/german/ASHE-Q-v5/eps0.0/seed0.csv`
- Metrics: `results/german/ASHE-Q-v5/eps0.0/seed0.json`
- Plan, repair levels and fitted maps: `results/german/ASHE-Q/plan_Q_seed0.json`, `results/german/ASHE-Q-v5/repair_seed0.json`, `.../maps/seed0.pkl`

The flags select the configuration evaluated in the paper. `--label-mode model` draws the label from the label model
fitted on the resolving columns and transported features, `--gate` enables the significance gate, and `--variant v5`
names the result folder (`ASHE-Q-v5`). A positive budget, e.g. `--budgets 0.05`, leaves the features with the largest
utility cost per unit of disparity partially unrepaired.

---

## 📊 Datasets

| Dataset | Records | Protected attributes | Cells | Resolving columns R | Label (positive) |
|---|---|---|---|---|---|
| `adult` | 45,222 | sex, race, age | 12 | workclass, education, education_num, capital gain, capital loss | income > 50K |
| `acs_income` | 195,665 | sex, race, age | 12 | education (SCHL) | income > 50K |
| `compas` | 6,172 | sex, race, age | 12 | priors count | no recidivism |
| `german` | 1,000 | sex, age | 4 | duration, savings, property | good credit risk |
| `credit_scoring` | 8,755 | sex, age | 4 | linked cards, INPS sum, INPS yes/no | class label 1 |

Age is binned (30/50 years on Adult and ACS Income, 25/45 on COMPAS, 25 on German credit, 36 on Credit scoring) and
race is binarized. On Credit scoring, two columns that almost determine the label are outcome columns: they are
generated but never used for prediction. Column roles are set per dataset in `config.yaml`. Which columns may justify
an outcome gap is a normative choice, so R is an input of the method and is not chosen by the LLM.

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

### 1. ASHE

```bash
./run_ashe.sh Q german compas credit_scoring adult acs_income
./run_ashe.sh D german compas credit_scoring adult acs_income
```

Finished seeds are skipped, so a stopped queue resumes where it left off. Logs go to `logs/`.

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
python scripts/paired_tests.py          # ASHE-Q against every baseline over (dataset, seed) pairs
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

- **Generator.** On Adult, ACS Income, Credit scoring and German credit, CSP_R of the labels generated by ASHE-Q
  exceeds its permutation null by 0.005 to 0.027, within sampling noise, against 0.06 to 0.44 in the real data.
  COMPAS is the exception, because the novelty step regenerates more than half of the records of some cells.
- **Classifiers on real records.** On ACS Income CSP_R falls from 0.38 (real data) to 0.23 for both backbones. On Adult
  the gap over the twelve cells falls from 0.32 to 0.26, the smallest among generators of comparable utility, at a
  cost of 0.01 to 0.03 AUC against the best LLM baseline. The transfer is incomplete because the real test features
  still carry the protected attributes through proxies.
- **Privacy.** No record of ASHE copies a rare training combination.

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
| `edge_tau` | 0.05 | level of the edge tests in plan induction |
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
