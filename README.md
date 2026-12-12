# Kaggle Titanic — Who Survived, and Can a Model Tell?

A leakage-safe, honestly validated solution to Kaggle's
[Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic),
written so that non-specialists can follow the story and specialists can audit the method.

**Author:** Bayhaqy · Kaggle [@baybayhaqy](https://www.kaggle.com/baybayhaqy) ·
GitHub [@bayhaqy](https://github.com/bayhaqy) · https://bayhaqy.my.id

**Notebook:** https://www.kaggle.com/code/baybayhaqy/notebook41e1803de2

## The story in 30 seconds

- About **4 in 10** passengers survived (342 of 891 in the training data).
- Women and children were prioritised — but class decided how much that helped:
  1st-class women survived **97%**, 3rd-class women only **50%**, 3rd-class men **13%**.
- Small families (2–4 people) survived best (**72%** for families of four);
  travelling alone (**30%**) or in a large family was dangerous. Families tended
  to live or die together.
- Missing data is itself a clue: age and cabin are missing far more often for
  3rd-class passengers, who survived least.
- A careful model gets about **84 of 100** passengers right on data it has never
  seen. Scores near 100% on this leaderboard come from looking up the historical
  passenger list, not from machine learning. This project does not do that.

## Results

| Model | Out-of-fold accuracy | Log-loss |
|---|---|---|
| Gender baseline ("all women live") | 0.7655 (leaderboard) | — |
| HistGradientBoosting (v1, single) | 0.8519 | — |
| 8-model ensemble (v1, OOF-tuned threshold) | 0.8507 | — |
| Calibrated 4-model ensemble (v2) | 0.8350 | 0.3867 |
| **CatBoost calibrated (v2, submitted)** | **0.8429** | **0.3799** |
| Public leaderboard (submitted 12 Dec 2026) | **0.77751** | rank 4,875 |

Full numbers, the leaderboard score and the audit trail are in
[`docs/results.md`](docs/results.md).

## Method (and why)

1. **EDA first, with uncertainty.** Survival rates carry Wilson 95% confidence
   intervals and sample sizes; interactions (Sex × Class, Title × Class),
   missingness patterns, effect sizes, mutual information and train-vs-test
   distribution checks separate real signal from small-sample noise.
2. **Features that encode the story.** Title from the passenger's name (fuses sex,
   child/adult status and social rank — the single strongest feature), family
   size, fare per person, cabin known/unknown, and an Empirical-Bayes-smoothed
   survival rate of the passenger's surname+ticket travel group, computed
   leave-one-out **inside each CV fold only**.
3. **A small, diverse, calibrated ensemble.** Logistic Regression, SVC,
   HistGradientBoosting and CatBoost, each sigmoid-calibrated inside the fold,
   combined by equal-weight soft voting at the natural 0.5 threshold. No ensemble
   weights or thresholds are tuned on the same out-of-fold predictions used to
   report the score — that "double-dipping" inflated v1 and was removed after an
   external best-practice audit.
4. **Honest validation.** Stratified 5-fold CV over 5 seeds (mean ± std, log-loss
   and Brier score alongside accuracy), plus a StratifiedGroupKFold reference
   score for generalisation to unseen travel groups. The leaderboard is checked
   once, after the model is frozen.
5. **Class imbalance, tested not assumed.** The target is 38.4% / 61.6% (1:1.6,
   mild). SMOTE, random oversampling and class weights were compared
   leakage-safely (resampling inside training folds only): all raised survivor
   recall but lowered accuracy, F1 and AUC, so none is used.

## Repository layout

```
notebooks/titanic_eda_model.ipynb   Dashboard + EDA + modelling + imbalance study (English)
src/train_titanic.py                Standalone training pipeline (same method as the notebook)
docs/results.md                     Scores, audit findings and decisions
results/                            Final verified submission file
scripts/download_data.sh            Fetch competition data with the Kaggle CLI
requirements.txt                    Python dependencies
```

Competition data (`train.csv`, `test.csv`) is **not** redistributed here; download
it from Kaggle with your own account (see below).

## How to run

```bash
pip install -r requirements.txt
bash scripts/download_data.sh        # requires Kaggle CLI + your kaggle.json
python src/train_titanic.py          # writes submission.csv and prints CV results
```

Or open `notebooks/titanic_eda_model.ipynb` on Kaggle with the Titanic
competition input attached and Run All.

## Limitations

~84% validated accuracy is close to the practical ceiling of manifest data.
The remaining errors come from things the data never recorded: how close a cabin
was to the boat deck, whether a gate was enforced, the ship's sudden list.
With 891 training rows, leaderboard scores are noisy (±2 points), so small
differences between models should not be over-interpreted.

## Licence

MIT — see `LICENSE`. Competition data remains under Kaggle's competition rules.
