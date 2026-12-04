# Addis Ababa Road Traffic Accident Severity Classification (`G31_T7Vr2-B5`)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikit-learn&logoColor=white)
![Model](https://img.shields.io/badge/Model-Decision%20Tree-2EA44F)
![Reproducibility](https://img.shields.io/badge/Random%20Seed-42-6E7681)

An end-to-end, leakage-free machine learning pipeline predicting 3-class road traffic accident severity (**Slight Injury**, **Serious Injury**, **Fatal Injury**) using police-recorded crash data from Addis Ababa. The study evaluates a regularized `DecisionTreeClassifier` across hyperparameter tuning, encoding/scaling invariance, class-imbalance strategies, data-regime stress tests, out-of-domain lighting shifts, and environmental feature ablations.

| Metadata | Details |
| :--- | :--- |
| **Theme / Task** | Theme 7 — Road Accidents (`Group G2`: 3-Class Severity Classification) |
| **Project / Pair ID** | `G31_T7Vr2-B5` (`T7Vr2-B5`) |
| **Primary Model** | `DecisionTreeClassifier` (`scikit-learn`) |
| **Authors** | KENDEL Nadjib & RAFIE Bazine (Section Groupe A3) |

---

## Repository Structure

```text
.
├── G31_T7Vr2-B5_notebook.ipynb        # Self-contained 8-cell experimental pipeline
├── G31_T7Vr2-B5_dataset_clean.csv     # Leakage-free cleaned dataset (13,063 × 26) with split_ref
├── G31_T7Vr2-B5_results.csv           # Master experiment ledger (15 logged configurations)
├── G31_T7Vr2-B5_report.pdf            # Technical report (methodology, results, error analysis)
├── requirements.txt                   # Pinned Python dependencies
└── README.md                          # Project documentation and reproduction guide
```

---

## How to Run

The entire pipeline executes sequentially from top to bottom with fixed random seeds (`random_state=42`) and no manual edits required.

### Option 1: Google Colab (Recommended)

1. Open `G31_T7Vr2-B5_notebook.ipynb` directly in **Google Colab** (via *File → Open notebook → GitHub*).
2. Place `raw_Addis_Ababa_city_RTA.csv` in the working directory when prompted (or allow the notebook's automatic Figshare download step to fetch it).
3. Select **Runtime → Run all** to execute all 8 cells and regenerate the cleaned dataset, experiment ledger, and diagnostic plots.

### Option 2: Local Environment (Jupyter)

1. **Clone the repository**
   ```bash
   git clone <https://github.com/nadjib-ken/T7Vr2-B5/tree/main>
   cd <T7Vr2-B5>
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # macOS / Linux
   source .venv/bin/activate
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   ```

3. **Install pinned dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch and execute the notebook**
   ```bash
   jupyter notebook G31_T7Vr2-B5_notebook.ipynb
   ```
   Place `raw_Addis_Ababa_city_RTA.csv` in the project root (or let the notebook fetch it automatically), then select **Kernel → Restart & Run All**.

---

## Dataset & Leakage-Prevention Protocol

- **Source:** Addis Ababa City Road Traffic Accident Severity Dataset (Enyew, 2025; Figshare DOI: `10.6084/m9.figshare.28122899`).
- **Sample Size & Class Imbalance:** `13,063` unique records (`0` exact duplicates) across 3 target classes (**34.6 : 1** majority-to-minority ratio):
  - **Slight Injury:** `10,776` (`82.49%`)
  - **Serious Injury:** `1,976` (`15.13%`)
  - **Fatal Injury:** `311` (`2.38%`)
- **Strict Target-Leakage Removal:** Six post-crash casualty variables (`number_of_casualties`, `casualty_class`, `casualty_gender`, `age_band_of_casualty`, `work_of_casuality`, `fitness_of_casuality`) are excluded prior to modeling, retaining `24` valid pre-crash predictors plus `accident_severity` and `split_ref` (`26` total columns).
- **Zero-Leakage Preprocessing:** Imputation, categorical encoding (`OneHotEncoder` / `OrdinalEncoder`), feature scaling (`StandardScaler`), and resampling (`RandomUnderSampler` / `SMOTENC`) are encapsulated strictly inside scikit-learn/imblearn `Pipeline` objects fitted only on training folds.
- **Locked Reference Split:** Stratified 80/20 split (`10,450` train / `2,613` held-out test) persisted in the `split_ref` column of `G31_T7Vr2-B5_dataset_clean.csv`.

---

## Notebook Pipeline Overview (8 Cells)

| Cell | Stage | Description |
| :---: | :--- | :--- |
| **1** | **Setup & Seeds** | Dependency imports, global `random_state=42`, and workspace configuration. |
| **2** | **Data Loading & EDA** | Raw ingestion, class-imbalance audit, missingness profiling, and lighting-risk breakdown. |
| **3** | **Cleaning & Leakage Removal** | Schema normalization, `hour_of_day` extraction, post-crash column removal, and locked 80/20 `split_ref`. |
| **4** | **Baselines & Hyperparameter Tuning** | `DummyClassifier` vs. unpruned CART vs. `GridSearchCV` (`max_depth` × `min_samples_leaf`) under 5×3 Repeated Stratified CV. |
| **5** | **Encoding, Scaling & Imbalance Study** | Controlled comparison of One-Hot vs. Ordinal encoding, Unscaled vs. `StandardScaler`, and `class_weight='balanced'` vs. `RandomUnderSampler` vs. `SMOTENC`. |
| **6** | **Held-Out Evaluation & Error Analysis** | Single final evaluation on the locked `2,613`-sample test split and confusion-matrix inspection. |
| **7** | **Stress Tests & Ablation** | 10-seed stratified hold-out, 10/90 small-data regime, Day → Night out-of-domain shift, and environmental ablation (no weather/light). |
| **8** | **Artifact Export** | Writes `G31_T7Vr2-B5_dataset_clean.csv`, `G31_T7Vr2-B5_results.csv`, and report figures. |

---

## Experimental Results Summary

All metrics below are logged in `G31_T7Vr2-B5_results.csv`. Cross-validation experiments report mean ± standard deviation across **5×3 Repeated Stratified CV**.

| Experiment | Configuration | Protocol | Macro-F1 | Fatal Recall | Balanced Acc | Fit Time (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline | `DummyClassifier` (`most_frequent`) | 5×3 CV | `0.3013` | `0.0000` | `0.3333` | `0.0061` |
| Baseline | Default Decision Tree (`max_depth=None`) | 5×3 CV | `0.4049 ± 0.0195` | `0.1819 ± 0.0411` | `0.4125 ± 0.0209` | `1.8687` |
| **Tuning (Best)** | **Tuned Tree (`max_depth=2, leaf=1`, One-Hot, Balanced)** | **5×3 CV** | **`0.4552 ± 0.0322`** | **`0.2503 ± 0.0558`** | **`0.4573 ± 0.0249`** | **`0.3067`** |
| Scaling Check | Tuned Tree (One-Hot + `StandardScaler`) | 5×3 CV | `0.4552 ± 0.0322` | `0.2503 ± 0.0558` | `0.4573 ± 0.0249` | `0.3092` |
| Encoding Check | Tuned Tree (`OrdinalEncoder`, Unscaled) | 5×3 CV | `0.3629 ± 0.0810` | `0.4335 ± 0.1594` | `0.4431 ± 0.0176` | `0.1533` |
| Imbalance | `RandomUnderSampler` | 5×3 CV | `0.3771 ± 0.0625` | `0.2811 ± 0.0746` | `0.4181 ± 0.0216` | `0.3979` |
| Imbalance | `SMOTENC` | 5×3 CV | `0.3256 ± 0.0220` | `0.2343 ± 0.0494` | `0.4025 ± 0.0235` | `4.7874` |
| **Final Test** | **Locked Reference Hold-Out (`n = 2,613`)** | **80/20** | **`0.4900`** | **`0.3387`** | **`0.4956`** | **`0.4205`** |
| Split Stability | 10-Seed Stratified Hold-Out (Seeds `42–51`) | 80/20 ×10 | `0.4795 ± 0.0197` | `0.2694 ± 0.0530` | `0.4768 ± 0.0195` | `0.5071` |
| Data Scarcity | Small-Data Regime (`10%` train / `90%` test) | 10/90 | `0.3634` | `0.2964` | `0.4197` | `0.0600` |
| Domain Shift | Out-of-Domain Shift (Train: Day → Test: Night) | OOD | `0.1142` | `0.2478` | `0.3561` | `0.2906` |
| Ablation | Without Weather & Light Conditions | 5×3 CV | `0.4552 ± 0.0322` | `0.2503 ± 0.0558` | `0.4573 ± 0.0249` | `0.2756` |

### Key Findings

- **Shallow Regularization Wins:** Constraining tree depth (`max_depth=2`) improves CV Macro-F1 by **+0.0503** over an unpruned tree (`0.4049 → 0.4552`) while cutting fit time by **6×** (`1.8687s → 0.3067s`).
- **Scale Invariance Confirmed:** Applying `StandardScaler` produces bit-identical predictions across all metrics (`0.4552` Macro-F1), empirically verifying CART's invariance to monotonic feature scaling.
- **Cost-Sensitive Weighting Beats Resampling:** `class_weight='balanced'` outperforms both `RandomUnderSampler` (`0.3771`) and `SMOTENC` (`0.3256`) at a fraction of the computational cost (`0.31s` vs. `4.79s`).
- **Severe Domain-Shift Vulnerability:** Evaluating a daylight-trained model on nighttime crashes drops Macro-F1 to `0.1142`, highlighting the need for nighttime-representative training data in deployment.

---

## Environment & Dependencies

Core library versions pinned in `requirements.txt`:

- `numpy==2.4.6`
- `pandas==2.2.3`
- `scikit-learn==1.6.1`
- `imbalanced-learn==0.14.2`
- `matplotlib==3.10.0`
- `seaborn==0.13.2`

---

## Data Attribution

> Enyew, M. (2025). *Addis Ababa City Road Traffic Accident Severity Dataset*. Figshare. DOI: `10.6084/m9.figshare.28122899`.
