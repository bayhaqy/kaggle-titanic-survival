# Research Method & References

This document explains *how* the study was done and *which prior research* each
choice rests on. It mirrors the "Research method & references" section of the
Kaggle notebook.

## 1. Research design

- **Problem type:** supervised binary classification on small tabular data
  (891 labelled training passengers, 418 test passengers), evaluated by accuracy.
- **Research questions:**
  1. Which passenger characteristics are associated with survival, and how
     strongly, once sample size and uncertainty are accounted for?
  2. How accurately can survival be predicted from manifest data alone, measured
     honestly on unseen passengers?
  3. Does class-imbalance handling (SMOTE, oversampling, class weights) help at
     a mild 38.4% / 61.6% class split when the metric is accuracy?
- **Unit of analysis:** one passenger. Travel groups (same surname + ticket) are
  treated as a clustering structure, not as independent rows, because companions
  tended to share the same fate.
- **Ethics / rules boundary:** only the competition data is used. Historical
  outcome lists (which would reveal test labels) are explicitly *not* used;
  near-100% leaderboard scores obtained that way are lookup, not modelling.

## 2. Exploratory analysis method

- Data-quality audit: shape, types, duplicates, impossible values (e.g. fare = 0).
- Missingness analysis: missing rates by class and survival rate when a value is
  missing vs present — missingness is treated as potentially informative, not
  automatically imputed away.
- Group survival rates reported with **Wilson 95% confidence intervals** and
  counts, so small groups (e.g. individual decks) are not over-interpreted [12].
- Interaction tables (Sex × Class, Title × Class) to find where additive rules break.
- Non-parametric comparison of Age/Fare distributions between survivors and
  non-survivors with the **Mann–Whitney U test** [13], reported with medians and
  effect sizes rather than p-values alone.
- Feature-signal ranking with **Cramér's V** (categorical), point-biserial
  correlation (numeric) and **mutual information** [14].
- Train-vs-test distribution comparison with two-sample **Kolmogorov–Smirnov**
  tests to check for covariate shift before trusting cross-validation.

## 3. Modelling method

- **Feature engineering** grounded in the EDA: Title extracted from Name (fuses
  sex, child/adult status and social rank), family size, fare per person,
  cabin known/unknown, and an Empirical-Bayes-smoothed survival rate of the
  passenger's surname+ticket travel group. Target-derived group statistics are
  computed leave-one-out **inside each training fold only**, following the
  ordered-target-statistics principle used to prevent target leakage [4].
- **Model family choice** follows the tabular-data literature: tree ensembles
  remain state of the art on medium-sized tabular data [7], and gradient-boosted
  trees are the standard strong baseline [2][3][4]. The final ensemble keeps four
  *diverse* learners — Logistic Regression, SVC, HistGradientBoosting and
  CatBoost — rather than many correlated tree models.
- **Calibration:** each learner is sigmoid (Platt) calibrated inside the fold
  [10][11], then combined by equal-weight soft voting at the natural 0.5
  threshold. Ensemble weights and thresholds are **not** tuned on the same
  out-of-fold predictions used to report performance (avoiding "double-dipping").
- **Validation:** stratified 5-fold cross-validation repeated over 5 seeds,
  preprocessing inside sklearn Pipelines per fold [1]; accuracy reported with
  fold mean ± std, log-loss and Brier score. A StratifiedGroupKFold score
  (groups = ticket) is reported as a lower bound for generalisation to unseen
  travel groups. The public leaderboard is checked once, after freezing the model.
- **Class imbalance:** SMOTE [5], random oversampling and class weights were
  compared with resampling inside training folds only. Consistent with the
  literature on mild imbalance [6][15], none improved accuracy/F1/AUC, so the
  final model uses no resampling and no class weights.
- **State of the art considered:** tabular foundation models such as TabPFN
  outperform tuned tree ensembles on datasets up to 10,000 rows [8][9]; it was
  not used here because the package/checkpoint was unavailable in the offline
  Kaggle environment and would harm repo reproducibility. It is the first
  candidate for a follow-up experiment.
- **Reproducibility:** explicit seeds for every estimator and splitter, package
  versions printed in the notebook, submission schema asserted mechanically
  (418 rows, exact PassengerId order, labels in {0,1}, no missing values).

## 4. Limitations

- 891 training rows: accuracy estimates carry roughly ±2 percentage points of
  noise; small model differences are not decisive.
- Manifest data cannot capture physical circumstances (distance to boat deck,
  gate enforcement, ship list), which bounds achievable accuracy near ~85%.
- The group feature helps only the 28.2% of test passengers with a labelled
  companion in train; the rest fall back to a demographic prior.
- EDA tests many features; p-values are treated as secondary to effect sizes
  and confidence intervals to limit false-positive storytelling.

## 5. References

1. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python.
   *Journal of Machine Learning Research*, 12, 2825–2830.
   https://jmlr.org/papers/v12/pedregosa11a.html
2. Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
   *Proceedings of the 22nd ACM SIGKDD*, 785–794. https://arxiv.org/abs/1603.02754
3. Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision
   Tree. *Advances in Neural Information Processing Systems*, 30.
   https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html
4. Prokhorenkova, L. et al. (2018). CatBoost: Unbiased Boosting with Categorical
   Features. *Advances in Neural Information Processing Systems*, 31.
   https://arxiv.org/abs/1706.09516
5. Chawla, N. V., Bowyer, K. W., Hall, L. O. & Kegelmeyer, W. P. (2002). SMOTE:
   Synthetic Minority Over-sampling Technique. *Journal of Artificial
   Intelligence Research*, 16, 321–357. https://doi.org/10.1613/jair.953
6. van den Goorbergh, R., van Smeden, M., Timmerman, D. & Van Calster, B. (2022).
   The harm of class imbalance corrections for risk prediction models.
   *Journal of the American Medical Informatics Association*, 29(9), 1525–1534.
   https://doi.org/10.1093/jamia/ocac093
7. Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). Why Do Tree-Based Models
   Still Outperform Deep Learning on Typical Tabular Data? *Advances in Neural
   Information Processing Systems*, 35 (Datasets and Benchmarks).
   https://papers.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf
8. Hollmann, N. et al. (2025). Accurate Predictions on Small Data with a Tabular
   Foundation Model. *Nature*, 637, 319–326.
   https://doi.org/10.1038/s41586-024-08328-6
9. Prior Labs (2025). TabPFN-2.5: Pushing the State of the Art in Tabular
   Foundation Models. Technical report. https://arxiv.org/abs/2511.08667
10. Platt, J. (1999). Probabilistic Outputs for Support Vector Machines and
    Comparisons to Regularized Likelihood Methods. In *Advances in Large Margin
    Classifiers*, MIT Press. https://www.microsoft.com/en-us/research/publication/probabilistic-outputs-for-support-vector-machines-and-comparisons-to-regularized-likelihood-methods/
11. Niculescu-Mizil, A. & Caruana, R. (2005). Predicting Good Probabilities with
    Supervised Learning. *Proceedings of the 22nd International Conference on
    Machine Learning*, 625–632. https://doi.org/10.1145/1102351.1102430
12. Wilson, E. B. (1927). Probable Inference, the Law of Succession, and
    Statistical Inference. *Journal of the American Statistical Association*,
    22(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953
13. Mann, H. B. & Whitney, D. R. (1947). On a Test of Whether One of Two Random
    Variables Is Stochastically Larger Than the Other. *Annals of Mathematical
    Statistics*, 18(1), 50–60. https://doi.org/10.1214/aoms/1177730491
14. Kraskov, A., Stögbauer, H. & Grassberger, P. (2004). Estimating Mutual
    Information. *Physical Review E*, 69, 066138.
    https://doi.org/10.1103/PhysRevE.69.066138
15. Google (n.d.). Machine Learning Crash Course: Classification — Handling
    Imbalanced Datasets. https://developers.google.com/machine-learning/crash-course/classification/handling-imbalanced-datasets
16. Kaggle (n.d.). Titanic — Machine Learning from Disaster (competition page,
    data dictionary and rules). https://www.kaggle.com/competitions/titanic
17. Kaggle (n.d.). Kaggle Notebooks Documentation.
    https://www.kaggle.com/docs/notebooks
18. Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
    https://doi.org/10.1023/A:1010933404324
19. Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting
    Machine. *Annals of Statistics*, 29(5), 1189–1232.
    https://doi.org/10.1214/aos/1013203451
20. Brier, G. W. (1950). Verification of Forecasts Expressed in Terms of
    Probability. *Monthly Weather Review*, 78(1), 1–3.
    https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2
