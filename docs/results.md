# Results

Competition: [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)
Notebook: https://www.kaggle.com/code/baybayhaqy/notebook41e1803de2 (private)
Author: Bayhaqy ([@baybayhaqy](https://www.kaggle.com/baybayhaqy))

## Submitted result

| Item | Value |
|---|---|
| Submitted | 12 December 2026, 10:38 WIB |
| Public leaderboard score | **0.77751** |
| Rank at submission | 4,875 |
| Predicted survived / died | 149 / 269 (of 418) |
| Model submitted | CatBoost (calibrated), selected by the pre-declared rule below |

The public score is below the cross-validated estimate. With 418 test rows the
leaderboard is noisy, and the group-aware validation below (0.8002) already
warned that generalisation to unseen travel groups is harder than the headline
CV suggests. The model was frozen before submission; the leaderboard was not
used for tuning.

## Cross-validated results (v2, audited)

Stratified 5-fold CV over 5 seeds, preprocessing and calibration inside folds,
threshold 0.5, no out-of-fold tuning of weights or threshold.

| Model | OOF accuracy | Fold mean ± std | Log-loss | Brier |
|---|---|---|---|---|
| Logistic Regression | 0.8328 | 0.8305 ± 0.0224 | 0.3965 | 0.1224 |
| SVC | 0.8249 | 0.8240 ± 0.0211 | 0.4139 | 0.1278 |
| HistGradientBoosting | 0.8316 | 0.8312 ± 0.0198 | 0.3933 | 0.1206 |
| **CatBoost** | **0.8429** | **0.8456 ± 0.0195** | **0.3799** | **0.1139** |
| Equal-weight calibrated ensemble | 0.8350 | 0.8379 ± 0.0203 | 0.3867 | 0.1175 |

Selection rule (declared before seeing results): submit the ensemble unless the
best single model beats it on **both** accuracy and log-loss. CatBoost did
(0.8429 vs 0.8350; 0.3799 vs 0.3867), so CatBoost was submitted.

Group-aware reference: StratifiedGroupKFold (groups = ticket) ensemble accuracy
**0.8002**, log-loss 0.4394 — a lower bound for unseen travel groups; 28.2% of
test passengers do have a labelled companion in train.

Predicted survival rate in test by Sex × Class (%): female 100 / 100 / 62.5
(classes 1/2/3); male 17.5 / 3.2 / 8.2.

## Earlier version (v1) and audit

V1 used an 8-model weighted ensemble with weights and threshold (0.44) tuned on
the same out-of-fold predictions used for reporting: OOF 0.8507, still below its
best member (HistGradientBoosting 0.8519). An external best-practice audit
(literature + Gemini consultation) flagged this double-dipping, uncalibrated
tree-heavy averaging, and unsmoothed group features. V2 fixed all three; its
honest OOF (0.8429) is lower than v1's inflated number but trustworthy.

## Class imbalance experiment

Train target: 342 survived (38.4%) vs 549 died (61.6%), ratio 1:1.6.
Leakage-safe comparison (resampling inside training folds only) of no
correction vs class weights vs random oversampling vs SMOTE across
HistGradientBoosting, XGBoost and RandomForest: corrections raised survivor
recall but lowered accuracy, F1 and ROC-AUC (e.g. HGB accuracy 0.8372 → 0.8137
with SMOTE). Conclusion: no imbalance correction in the final model.

## Key EDA findings

- Female survival 74.2% vs male 18.9%; by class 63.0% / 47.3% / 24.2%.
- Interaction matters: 1st-class women 96.8% survived, 3rd-class women 50.0%.
- Title is the strongest single feature (Cramér's V 0.569): Mrs 79.4%, Mr 15.7%.
- Family size has an inverted-U: size 4 best (72.4%), alone 30.4%, size 5+ poor.
- 59.6% of multi-member travel groups all lived or all died.
- Missingness is informative: cabin missing 30.0% survival vs known 66.7%;
  age/cabin missingness concentrates in 3rd class.
- No material train-vs-test distribution shift (all KS p > 0.69).

Method and references: [`research-method.md`](research-method.md).
