"""Kaggle Titanic — leakage-safe ensemble, v2 after best-practice audit.

Changes vs v1 (Gemini + literature audit, 12 Dec 2026):
- Pruned to 4 diverse learners (LogisticRegression, SVC, HistGradientBoosting,
  CatBoost) instead of 8 mostly-tree models.
- Sigmoid probability calibration inside each outer fold.
- Equal-weight soft voting at threshold 0.5: no OOF double-dipping for
  ensemble weights or threshold. OOF log-loss/Brier reported alongside accuracy.
- Empirical-Bayes smoothing of the surname+ticket group-survival feature
  toward the Sex x Pclass prior (m=3), instead of raw leave-one-out rates.
- StratifiedGroupKFold (groups=Ticket) reference score as a lower bound for
  generalisation to unseen travel groups.
- Explicit seeds everywhere; submission schema asserted before writing.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEEDS = [42, 7, 2026, 123, 999]
SMOOTHING_M = 3.0


def find_data() -> tuple[str, str]:
    for base in ["/kaggle/input/competitions/titanic", "/kaggle/input/titanic", ".", "data"]:
        tr, te = os.path.join(base, "train.csv"), os.path.join(base, "test.csv")
        if os.path.exists(tr) and os.path.exists(te):
            return tr, te
    raise FileNotFoundError("train.csv/test.csv not found; attach the Titanic competition input first.")


TITLE_MAP = {
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
    "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare",
    "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare",
}


def base_features(df: pd.DataFrame, ticket_sizes: pd.Series) -> pd.DataFrame:
    """Deterministic per-row features (no label) — safe to compute once.

    TicketGroupSize uses the full manifest (train+test) because Fare is a
    group ticket price; this is label-free and identical in CV and inference.
    """
    x = pd.DataFrame(index=df.index)
    x["Pclass"] = df["Pclass"]
    x["Sex"] = (df["Sex"] == "female").astype(int)
    x["Age"] = df["Age"]
    x["AgeMissing"] = df["Age"].isna().astype(int)
    x["SibSp"] = df["SibSp"]
    x["Parch"] = df["Parch"]
    x["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    x["IsAlone"] = (x["FamilySize"] == 1).astype(int)
    x["Fare"] = df["Fare"]
    x["TicketGroupSize"] = df["Ticket"].map(ticket_sizes).fillna(1)
    x["FarePerPerson"] = df["Fare"] / x["TicketGroupSize"]
    x["CabinKnown"] = df["Cabin"].notna().astype(int)
    x["Embarked"] = df["Embarked"].fillna("S")
    title = df["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    x["Title"] = title.replace(TITLE_MAP).fillna("Rare")
    x.loc[~x["Title"].isin(["Mr", "Mrs", "Miss", "Master", "Rare"]), "Title"] = "Rare"
    x["IsChild"] = (df["Age"] < 16).astype(float)
    x.loc[df["Age"].isna(), "IsChild"] = np.nan
    x["SexPclass"] = x["Sex"].astype(str) + "_" + x["Pclass"].astype(str)
    x["TitlePclass"] = x["Title"] + "_" + x["Pclass"].astype(str)
    return x


def group_keys(df: pd.DataFrame) -> pd.Series:
    surname = df["Name"].str.split(",").str[0].str.strip().str.lower()
    return surname + "|" + df["Ticket"].astype(str)


def add_group_survival(x, keys, ref_keys, ref_y, self_exclude, ref_x=None):
    """Empirical-Bayes smoothed survival rate of other group members.

    p_group = (sum of companion outcomes + m * prior) / (n_companions + m),
    prior = Sex x Pclass survival rate in the reference (training) fold.
    Passengers with no labelled companion fall back to their demographic prior
    instead of an uninformative 0.5. Reference data only — no leakage.
    """
    stats = pd.DataFrame({"k": ref_keys.values, "y": np.asarray(ref_y)}).groupby("k")["y"].agg(["sum", "count"])
    sums = keys.map(stats["sum"]).fillna(0).to_numpy(dtype=float)
    counts = keys.map(stats["count"]).fillna(0).to_numpy(dtype=float)
    if self_exclude:
        sums = sums - np.asarray(ref_y, dtype=float)
        counts = counts - 1
    counts = np.maximum(counts, 0)

    if ref_x is not None:
        prior_table = pd.DataFrame({
            "SexPclass": ref_x["SexPclass"].values, "y": np.asarray(ref_y),
        }).groupby("SexPclass")["y"].mean()
        overall = float(np.mean(ref_y))
        prior = x["SexPclass"].map(prior_table).fillna(overall).to_numpy(dtype=float)
    else:
        prior = np.full(len(x), float(np.mean(ref_y)))

    x = x.copy()
    x["GroupSurvivalRate"] = (sums + SMOOTHING_M * prior) / (counts + SMOOTHING_M)
    x["GroupKnown"] = (counts > 0).astype(int)
    x["GroupKnownCount"] = counts
    return x


def build_models(seed: int) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    models = {
        "logreg": LogisticRegression(C=0.1, max_iter=2000, random_state=seed),
        "svc": SVC(C=1.0, gamma="scale", probability=True, random_state=seed),
        "hgb": HistGradientBoostingClassifier(learning_rate=0.05, max_depth=3,
                                              max_iter=300, random_state=seed),
    }
    try:
        from catboost import CatBoostClassifier
        models["catboost"] = CatBoostClassifier(iterations=600, learning_rate=0.03, depth=5,
                                                random_seed=seed, verbose=False, thread_count=1)
    except ImportError:
        pass
    return models


def make_pipeline(model, cat_cols, num_cols):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    pipe = Pipeline([("pre", pre), ("model", model)])
    # Sigmoid (Platt) calibration, fitted on inner folds of the training fold.
    return CalibratedClassifierCV(pipe, method="sigmoid", cv=3)


def evaluate(train, test, y, x_base, x_test_base, keys, keys_test, cat_cols, num_cols):
    from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold

    model_names = list(build_models(SEEDS[0]).keys())
    print("Models (pruned, diverse, calibrated):", model_names)
    oof = {m: np.zeros(len(train)) for m in model_names}
    oof_counts = np.zeros(len(train))
    test_pred = {m: np.zeros(len(test)) for m in model_names}
    fold_scores = {m: [] for m in model_names + ["ensemble"]}
    n_fits = 0

    for seed in SEEDS:
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=seed)
        for tr_idx, va_idx in cv.split(x_base, y):
            x_tr = add_group_survival(x_base.iloc[tr_idx], keys.iloc[tr_idx],
                                      keys.iloc[tr_idx], y.iloc[tr_idx],
                                      self_exclude=True, ref_x=x_base.iloc[tr_idx])
            x_va = add_group_survival(x_base.iloc[va_idx], keys.iloc[va_idx],
                                      keys.iloc[tr_idx], y.iloc[tr_idx],
                                      self_exclude=False, ref_x=x_base.iloc[tr_idx])
            x_te = add_group_survival(x_test_base, keys_test,
                                      keys.iloc[tr_idx], y.iloc[tr_idx],
                                      self_exclude=False, ref_x=x_base.iloc[tr_idx])
            fold_pred = []
            for name, model in build_models(seed).items():
                pipe = make_pipeline(model, cat_cols, num_cols)
                pipe.fit(x_tr, y.iloc[tr_idx])
                p_va = pipe.predict_proba(x_va)[:, 1]
                oof[name][va_idx] += p_va
                test_pred[name] += pipe.predict_proba(x_te)[:, 1]
                fold_scores[name].append(accuracy_score(y.iloc[va_idx], p_va >= 0.5))
                fold_pred.append(p_va)
            fold_scores["ensemble"].append(
                accuracy_score(y.iloc[va_idx], np.mean(fold_pred, axis=0) >= 0.5))
            oof_counts[va_idx] += 1
            n_fits += 1

    for m in model_names:
        oof[m] /= np.maximum(oof_counts, 1)
        test_pred[m] /= n_fits
    oof_ens = np.mean([oof[m] for m in model_names], axis=0)
    test_ens = np.mean([test_pred[m] for m in model_names], axis=0)

    print("\nOut-of-fold results (threshold 0.5, no OOF tuning):")
    for m in model_names + ["ensemble"]:
        p = oof_ens if m == "ensemble" else oof[m]
        fs = fold_scores[m]
        print(f"{m:10s} accuracy {accuracy_score(y, p >= 0.5):.4f} "
              f"(fold mean {np.mean(fs):.4f} +/- {np.std(fs):.4f}) "
              f"log-loss {log_loss(y, p):.4f} Brier {brier_score_loss(y, p):.4f}")

    # Reference: generalisation to unseen travel groups (lower bound).
    groups = train["Ticket"].astype(str)
    gkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    g_oof = np.zeros(len(train))
    for tr_idx, va_idx in gkf.split(x_base, y, groups):
        x_tr = add_group_survival(x_base.iloc[tr_idx], keys.iloc[tr_idx],
                                  keys.iloc[tr_idx], y.iloc[tr_idx],
                                  self_exclude=True, ref_x=x_base.iloc[tr_idx])
        x_va = add_group_survival(x_base.iloc[va_idx], keys.iloc[va_idx],
                                  keys.iloc[tr_idx], y.iloc[tr_idx],
                                  self_exclude=False, ref_x=x_base.iloc[tr_idx])
        preds = []
        for name, model in build_models(42).items():
            pipe = make_pipeline(model, cat_cols, num_cols)
            pipe.fit(x_tr, y.iloc[tr_idx])
            preds.append(pipe.predict_proba(x_va)[:, 1])
        g_oof[va_idx] = np.mean(preds, axis=0)
    print(f"\nStratifiedGroupKFold (unseen tickets) ensemble accuracy: "
          f"{accuracy_score(y, g_oof >= 0.5):.4f} log-loss {log_loss(y, g_oof):.4f}")
    print("(Lower bound: in the real test set 28.2% of passengers do have a "
          "labelled companion in train, so the headline CV is the better estimate.)")

    return oof, oof_ens, test_pred, test_ens, model_names


def main() -> None:
    from sklearn.metrics import accuracy_score

    train_path, test_path = find_data()
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    y = train["Survived"].astype(int)

    ticket_sizes = pd.concat([train["Ticket"], test["Ticket"]]).value_counts()
    x_base = base_features(train, ticket_sizes)
    x_test_base = base_features(test, ticket_sizes)
    keys, keys_test = group_keys(train), group_keys(test)
    cat_cols = ["Embarked", "Title", "SexPclass", "TitlePclass"]
    num_cols = [c for c in x_base.columns if c not in cat_cols] + \
        ["GroupSurvivalRate", "GroupKnown", "GroupKnownCount"]

    oof, oof_ens, test_pred, test_ens, model_names = evaluate(
        train, test, y, x_base, x_test_base, keys, keys_test, cat_cols, num_cols)

    # Pre-declared selection rule: submit the equal-weight calibrated ensemble
    # unless the best single model beats it on BOTH accuracy and log-loss.
    from sklearn.metrics import log_loss
    best_single = max(model_names, key=lambda m: accuracy_score(y, oof[m] >= 0.5))
    ens_acc, single_acc = accuracy_score(y, oof_ens >= 0.5), accuracy_score(y, oof[best_single] >= 0.5)
    ens_ll, single_ll = log_loss(y, oof_ens), log_loss(y, oof[best_single])
    if single_acc > ens_acc and single_ll < ens_ll:
        chosen, chosen_test = best_single, test_pred[best_single]
        print(f"\nSelection: best single model '{best_single}' beats ensemble on "
              f"accuracy ({single_acc:.4f} vs {ens_acc:.4f}) and log-loss "
              f"({single_ll:.4f} vs {ens_ll:.4f}); submitting it.")
    else:
        chosen, chosen_test = "ensemble", test_ens
        print(f"\nSelection: calibrated equal-weight ensemble "
              f"(accuracy {ens_acc:.4f}, log-loss {ens_ll:.4f}); best single "
              f"'{best_single}' ({single_acc:.4f}, {single_ll:.4f}) does not beat "
              f"it on both criteria.")

    submission = pd.DataFrame({
        "PassengerId": test["PassengerId"].astype(int),
        "Survived": (chosen_test >= 0.5).astype(int),
    })
    assert list(submission.columns) == ["PassengerId", "Survived"]
    assert len(submission) == 418
    assert (submission["PassengerId"].values == test["PassengerId"].values).all()
    assert submission["Survived"].isin([0, 1]).all() and submission.notna().all().all()
    submission.to_csv("submission.csv", index=False)
    print("submission.csv written and validated:", submission["Survived"].value_counts().to_dict())

    # Sanity: predicted survival by subgroup should respect known patterns.
    check = test.assign(pred=submission["Survived"].values)
    print("\nPredicted survival rate by Sex x Pclass (test):")
    print((check.pivot_table(index="Sex", columns="Pclass", values="pred", aggfunc="mean") * 100).round(1))


if __name__ == "__main__":
    main()
