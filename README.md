# Personality Type Predictor

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn 1.9](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![MLflow 3.18](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![Streamlit 1.67](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)

**A Streamlit app that predicts one of four personality types from 19 IPIP Big Five answers plus age, gender and dominant hand — built end-to-end with a leak-free scikit-learn pipeline and full MLflow experiment tracking.**

A supervised machine-learning project that predicts a person's **personality type**: **Moderate, Resilient, Overcontroller or Undercontroller**. The prediction comes from their answers to 19 Big Five (IPIP) survey questions plus age, gender and dominant hand. The workflow goes from raw data through EDA, a leak-free scikit-learn pipeline, model comparison with stratified cross-validation, and experiment tracking with MLflow, to a **Streamlit app** where anyone can fill in the questionnaire and get a prediction.

![App demo](images/demo_prediction.gif)

> Notebooks: [EDA on nbviewer](https://nbviewer.org/github/esosaphilip/Personality_type_predictor_ml/blob/main/eda.ipynb) · [Modeling on nbviewer](https://nbviewer.org/github/esosaphilip/Personality_type_predictor_ml/blob/main/modeling.ipynb)

---

## Table of contents

- [Project structure](#project-structure)
- [Setup](#setup)
- [How to reproduce](#how-to-reproduce)
- [Data and EDA decisions](#data-and-eda-decisions)
- [Modeling](#modeling)
- [The app](#the-app)
- [Key finding: the target is a formula](#key-finding-the-target-is-a-formula)
- [Limitations and next steps](#limitations-and-next-steps)

---

## Project structure

```
Personality_type_predictor_ml/
├── README.md              # this file: what the project is and how to reproduce it
├── requirements.txt       # Python packages needed for the notebooks and the app
├── .gitignore             # keeps MLflow files, the virtual environment and caches out of Git
├── eda.ipynb              # explores data/data.csv, cleans it, saves data/data_processed.csv
├── modeling.ipynb         # pipeline, model comparison, tuning, MLflow logging, saves pipeline.pkl
├── pipeline.pkl           # the trained champion pipeline (preprocessing + model), used by app.py
├── app.py                 # Streamlit app: questionnaire → predicted personality type
├── images/                # screenshots and animated demos used in this README
└── data/
    ├── data.csv           # raw questionnaire data (starting dataset)
    ├── data_processed.csv # cleaned dataset produced by eda.ipynb
    └── codebook.txt       # meaning of every column, the answer scale and how the target was built
```

Not in the repository (created on your machine when you run `modeling.ipynb`): `mlflow.db`, `mlruns/`, `mlartifacts/`.

---

## Setup

Requires Python 3.12 (3.10+ should work).

```bash
git clone https://github.com/esosaphilip/Personality_type_predictor_ml.git
cd Personality_type_predictor_ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## How to reproduce

Run everything **from the project root folder**, so the relative paths (`data/...`, `mlflow.db`, `pipeline.pkl`) work.

1. **Run `eda.ipynb`** from top to bottom.
   It reads `data/data.csv`, checks the data and saves the cleaned file **`data/data_processed.csv`**.
2. **Run `modeling.ipynb`** from top to bottom.
   It reads `data/data_processed.csv`, compares 4 models with 5-fold stratified cross-validation, tunes the champion with `GridSearchCV`, logs every run to MLflow (experiment **"Personality Prediction Experiment"**), and in the last cell saves the champion pipeline as **`pipeline.pkl`**.
3. **Open the MLflow UI** to see the evidence:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```
   Open http://127.0.0.1:5000 (on macOS, if port 5000 is busy, add `--port 5001` and open http://127.0.0.1:5001).
   - Run **"personality model comparison"**: 4 child runs (dummy, Random Forest, Logistic Regression, KNN). Sort by **`f1_macro_cv_mean`** to see the ranking.
   - Run **"Logistic Regression Hyperparameter Tuning"**: the grid search over `C`, with the best parameters and the best CV score.
4. **Champion selection (judgement step).** The champion is the model with the **highest mean cross-validated F1-macro** whose lead is larger than the spread (± std) between folds. In this project, that is **Logistic Regression** with `class_weight="balanced"`. `modeling.ipynb` saves exactly this model (`grid_lr.best_estimator_`) to `pipeline.pkl`.
5. **Start the app:**
   ```bash
   streamlit run app.py
   ```
   Answer the 19 questions (1 = Disagree … 5 = Agree), enter age, gender and dominant hand, then click **Predict**.

---

## Data and EDA decisions

The dataset is a course-prepared version of the IPIP Big Five data: 19,719 rows, 22 input columns plus the target. See `data/codebook.txt`.

| Group | Columns |
|---|---|
| Neuroticism (N) | N1–N10 (all 10 questions) |
| Extraversion (E) | E1, E3, E4, E5, E7, E9, E10 (7 of 10) |
| Conscientiousness (C) | C4 (1 question) |
| Agreeableness (A) | A4 (1 question) |
| Demographics | age, gender, hand |
| Target | `target` (4 personality types) |

| What I saw | What it means | What I did |
|---|---|---|
| `describe()` showed a minimum of **0** in the answer columns | 0 is not on the 1–5 scale, so it marks a skipped question. This missing value is hidden as a number, and `isna()` can't see it | traced every 0 to **one single row** and removed it → **19,718 rows** in `data_processed.csv` |
| `hand`: ~100 missing (~0.5 %) | small, random-looking gaps | `SimpleImputer(strategy="most_frequent")` inside the pipeline |
| `gender`: 24 missing | filling with the most common value would guess who someone is | `SimpleImputer(strategy="constant", fill_value="missing")` inside the pipeline |
| Target ≈ 43 % / 31 % / 14 % / 11 % | mildly imbalanced, so accuracy would flatter the biggest class | stratified split and stratified CV, metric **F1-macro** |
| Answer columns stored as integers | integers can't hold missing values, which matters for the app | numeric columns converted to `float64` before training |

All imputing, scaling and encoding happens **inside the pipeline**, fitted on the training data only. The same transformations are applied automatically in the app.

---

## Modeling

- **Split:** 80 / 20, stratified, `random_state=42`. The test set is used only for the final check.
- **Preprocessing:** a `ColumnTransformer` with
  - numeric columns → `SimpleImputer(mean)` + `StandardScaler`
  - `gender` → `SimpleImputer(constant)` + `OneHotEncoder(handle_unknown="ignore")`
  - `hand` → `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`
- **Candidates**, each in its own `Pipeline` with the same preprocessing:

| Model | CV F1-macro (5-fold, mean ± std) |
|---|---|
| Dummy (always "Moderate"), baseline | 0.150 ± 0.000 |
| K-Nearest Neighbors | 0.725 ± 0.005 |
| Random Forest | 0.747 ± 0.008 |
| **Logistic Regression (`class_weight="balanced"`)** | **0.781 ± 0.010** |

![MLflow model comparison](images/mlflow_comparison.png)

*All runs tracked in MLflow, sorted by 5-fold CV F1-macro.*

- **Tuning:** `GridSearchCV` over `C ∈ {0.01, 0.1, 1, 10, 100}` for Logistic Regression → **best `C` = 10, best CV F1-macro = 0.782** (MLflow run "Logistic Regression Hyperparameter Tuning").

![MLflow hyperparameter search](images/mlflow_champion.png)

*MLflow run for the tuning grid search: best CV F1-macro 0.782.*

- **Why F1-macro:** every class counts equally, so the small classes (Overcontroller, Undercontroller) can't hide behind the large one.

### Final test result (champion, used once on the held-out 20 %)

**Test F1-macro: 0.78** (0.779), almost identical to the CV score (0.782), so the model generalises and doesn't overfit.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Moderate | 0.90 | 0.72 | 0.80 |
| Overcontroller | 0.70 | 0.86 | 0.77 |
| Resilient | 1.00 | 1.00 | 1.00 |
| Undercontroller | 0.45 | 0.68 | 0.54 |

`class_weight="balanced"` raised Undercontroller recall from **0.29 to 0.68**. The price is lower Moderate recall and lower Undercontroller precision.

---

## The app

The Streamlit app collects the 19 answers (1 = Disagree … 5 = Agree), age, gender and dominant hand, and returns the predicted personality type as a **single label** — it does not show class probabilities.

<table>
<tr>
<td width="50%"><img src="images/app_prediction.png" alt="App after a prediction" width="100%"></td>
<td width="50%"><img src="images/app_warning.png" alt="Warning when gender or hand is empty" width="100%"></td>
</tr>
<tr>
<td>Fill in the questionnaire, choose gender and hand, click <b>Predict</b> → the predicted personality type is shown.</td>
<td>Leave gender or dominant hand empty and click <b>Predict</b> → a warning appears instead of a prediction (input validation).</td>
</tr>
</table>

The validation step, animated:

![Warning when gender or hand is empty](images/demo_warning.gif)

---

## Key finding: the target is a formula

The codebook shows that the target was **calculated from the same answers used as features**: the answers become OCEAN trait z-scores, and then fixed rules assign the type. The model therefore mostly **learns the labelling rule back**:

| Type | Rule | Questions available | Result |
|---|---|---|---|
| Resilient | N < −0.5 | all 10 N | perfect (1.00): the model can rebuild the N score |
| Overcontroller | E < −0.5 and N > 0.5 | all N, 7 of 10 E | good: most, but not all, of the rule is visible |
| Undercontroller | C < −0.2 and A < −0.2 | 1 C, 1 A | weakest: most of the rule's inputs are missing |
| Moderate | default | — | everything else |

This also explains why a **linear** model wins: a trait score is a weighted sum of answers, and logistic regression learns thresholds on such sums well.

---

## Limitations and next steps

- The scores show how well the **labelling rule** can be rebuilt, not how well a real psychological assessment would work. The app is a learning project, **not a diagnostic tool**.
- Undercontroller is limited by missing information (only one C and one A question). More C and A questions would help more than more tuning.
- The test set was looked at more than once during development. In a production project, the decision would be made on CV only, with one final test.
- The app shows only the predicted label, not the model's **confidence**. A next step is to display `predict_proba`, so the user sees how certain the model is.
- Data quality found after submission: **3 exact duplicate rows** and **27 "straight-lining" respondents** (the same answer to all 19 questions), about **0.1 %** of the data. The next version removes them during EDA and retrains.
- Next steps: tune `C` and `class_weight` together; inspect the logistic regression coefficients; deploy to Streamlit Community Cloud.

---

*Eseosa Philip Edosomwan, MSIT AI/ML Engineer program, Advanced 1 (Machine Learning)*
