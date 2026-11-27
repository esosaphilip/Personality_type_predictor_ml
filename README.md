# Personality Type Classification (IPIP Big Five)

Predicting a person's **personality type** (Moderate, Resilient, Overcontroller, Undercontroller) from their answers to a Big Five personality survey plus basic demographics. The project is built with a leak-free scikit-learn pipeline, stratified cross-validation and a baseline model.

> 📓 **View the notebook:** [nbviewer](https://nbviewer.org/github/esosaphilip/Personality_type_predictor_ml/blob/main/modeling.ipynb) · [Open in Colab](https://colab.research.google.com/github/esosaphilip/Personality_type_predictor_ml/blob/main/modeling.ipynb)

---

## 1. The problem

- **Task:** multiclass classification (4 classes)
- **Input:** 19 survey answers (scale 1–5) + `age`, `gender`, `hand`
- **Output:** one of the four personality types
- **Metric:** **F1-macro**. Every class counts equally, so the small classes (Overcontroller, Undercontroller) can't be hidden behind the big one.

## 2. The data

A processed version of the **IPIP Big Five** dataset, prepared for the MSIT AI/ML Engineer bootcamp. It has 19,719 rows.

| Group | Columns | Notes |
|---|---|---|
| Neuroticism (N) | N1–N10 | all 10 questions |
| Extraversion (E) | E1, E3, E4, E5, E7, E9, E10 | 7 of 10 questions |
| Conscientiousness (C) | C4 | only 1 question |
| Agreeableness (A) | A4 | only 1 question |
| Demographics | age, gender, hand | gender / hand have a few missing values |
| **Target** | `target` | derived from OCEAN z-scores (see §6) |

Answer scale: 1 = Disagree · 2 = Slightly disagree · 3 = Neutral · 4 = Slightly agree · 5 = Agree.

The class balance is **mildly imbalanced**:

| Moderate | Resilient | Overcontroller | Undercontroller |
|---|---|---|---|
| ~43 % | ~31 % | ~14 % | ~11 % |

## 3. EDA: what I found and what I did

| What I saw | What it means | What I did |
|---|---|---|
| `describe()` showed a min of **0** on answer columns | 0 is not on the 1–5 scale, so a question was skipped. This missing value is hidden as a number, and `isna()` can't see it. | Traced every 0 to **one single row** (a person who skipped many questions) and removed it, leaving **19,718 rows** |
| `hand`: ~100 missing (~0.5 %) | small, random-looking gaps | `SimpleImputer(strategy="most_frequent")` (Right) |
| `gender`: 24 missing | filling with "Female" would be a guess about who someone is | `SimpleImputer(strategy="constant", fill_value="unknown")` |
| Target is 43 / 31 / 14 / 11 % | accuracy would flatter the big class | stratified split + stratified CV, F1-macro |

All imputing, scaling and encoding happens **inside the pipeline**, fitted on the training data only, so nothing leaks from the test set. The raw data in `data/raw/` stays untouched. The cleaned copy is written by code to `data/processed/`.

## 4. Approach

1. **Train/test split:** stratified, with a fixed `random_state`. The test set is locked away until the end.
2. **Preprocessing:** a `ColumnTransformer` with one numeric pipeline (imputer + scaler) and one categorical pipeline (imputer + one-hot encoder).
3. **Models:** every model gets its own `clone(preprocessor)` in a `Pipeline`:
   - `DummyClassifier(strategy="most_frequent")` as the **baseline**
   - `LogisticRegression` (linear)
   - `RandomForestClassifier` (tree ensemble)
   - `KNeighborsClassifier` (distance-based)
4. **Comparison:** `StratifiedKFold(n_splits=5, shuffle=True)` + `cross_val_score(scoring="f1_macro")`, with the same folds for every model.
5. **Tuning:** `GridSearchCV` on the winner only.
6. **Final check:** the test set.

## 5. Results

### Model comparison (5-fold CV, F1-macro)

| Model | CV F1-macro |
|---|---|
| Dummy (always "Moderate") | 0.150 ± 0.000 |
| KNN | 0.725 ± 0.005 |
| Random Forest | 0.747 ± 0.008 |
| **Logistic Regression** | **0.767 ± 0.008** |

All three real models are about **5× better than the baseline**. Logistic Regression wins: its 0.02 lead over Random Forest is more than twice the spread, so it is not luck. It is also the fastest and the easiest to explain.

### Tuning Logistic Regression

| Step | CV F1-macro | Notes |
|---|---|---|
| Default (C = 1) | 0.767 ± 0.008 | |
| GridSearchCV, C ∈ {0.01, 0.1, 1, 10, 100} | 0.767 | best C = 10, no real gain: the default was already good |
| + `class_weight="balanced"` | **0.781 ± 0.010** | best C = ___ |

`class_weight="balanced"` makes mistakes on the small classes cost more:

| Class | Recall before | Recall after |
|---|---|---|
| Undercontroller | 0.29 | **0.68** |
| Moderate | ___ | 0.72 |
| Overcontroller | ~0.80 | ___ |
| Resilient | 1.00 | 1.00 |

The **trade-off** is that the model now calls fewer people "Moderate", but it catches more than twice as many Undercontrollers, and F1-macro goes up overall.

**Test set F1-macro:** ___. It is close to the CV score, so the model generalises and doesn't overfit.

## 6. Key finding: the target is a formula

The perfect score for **Resilient** (precision = recall = 1.0) was a red flag, so I checked the codebook. The target was **not** labelled by a psychologist. It was **calculated from the same answers that are used as features**: the answers are turned into OCEAN trait z-scores, and then fixed rules are applied.

| Type | Rule | Questions available | Result |
|---|---|---|---|
| Resilient | N < −0.5 | all 10 N | **perfect**: the model rebuilds the N score exactly |
| Overcontroller | E < −0.5 and N > 0.5 | 10 N, 7 of 10 E | good (~0.8): it missing some Question from E therefore it could not be perfect. |
| Undercontroller | C < −0.2 and A < −0.2 | 1 C, 1 A | **weakest**: most of the rule's inputs are missing |
| Moderate | default | — | everything else |
| ~~Reserved~~ | E < −0.5 and N < −0.5 | — | removed from the course dataset by the instructor |

**What this means:** the model is mostly **learning the labelling rule back**, not discovering personality. This also explains why a **linear** model wins: a trait score is basically a weighted sum of answers, and a linear model is good at learning a threshold on a sum. The weak class is weak because of **missing information**, not because of a bad model. More C and A questions would fix it better than any tuning.

## 7. Honest notes / limitations

- I looked at the test set more than once (before and after `class_weight`). In a real project, I would decide using CV only and use the test set **once** at the end.
- Because the target is derived from the features, these scores show how well the rule can be rebuilt, not how well a real-world personality assessment would work.
- The dataset was course-prepared (one class removed), so the results are not comparable to the published Big Five research.

## 8. Next steps

- [ ] Look at the confusion matrix: which classes get mixed up?
- [ ] Tune `C` and `class_weight` together in one grid
- [ ] Check the logistic regression coefficients: do the N items carry the most weight, as the rule predicts?
- [ ] Save the final pipeline with `joblib` and track the runs with MLflow

## 9. Project structure

```
├── data/
│   ├── raw/data.csv          # original, never modified (git-ignored)
│   └── processed/            # written by the notebook (git-ignored)
├── <NOTEBOOK>.ipynb          # EDA → pipeline → models → conclusion
├── requirements.txt
├── .gitignore                # .venv/, data/
└── README.md
```

## 10. How to run

```bash
git clone https://github.com/<USER>/<REPO>.git
cd <REPO>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put data.csv into data/raw/
jupyter notebook
```

**requirements.txt**
```
pandas
numpy
scikit-learn
jupyter
```

## Tech stack
Python · pandas · scikit-learn (Pipeline, ColumnTransformer, SimpleImputer, StratifiedKFold, cross_val_score, GridSearchCV)

---
*Built by Eseosa Philip Edosomwan as part of the MSIT AI/ML Engineer bootcamp.*