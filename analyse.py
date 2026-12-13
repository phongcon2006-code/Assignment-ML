"""Compare model settings, test the chosen model and save the scores in poster_evidence/results.json."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
OUT = HERE / "poster_evidence"
OUT.mkdir(exist_ok=True)
CAT = ["inspection_season", "inspection_window"]
FLEX_LIMIT = 60  # The cutoff sits in the gap between 40.5 and the two unusual readings of 91.16.


def split_by_class(data):
    """Split each outcome group separately to keep failure rates similar across sets."""
    rng = np.random.default_rng(42)
    train, validation, test = [], [], []
    # Split failures and non-failures separately so each set has a similar failure rate.
    for _, group in data.groupby("failure"):
        indices = rng.permutation(group.index)
        size = round(0.2 * len(indices))
        test.extend(indices[:size])
        validation.extend(indices[size:2 * size])
        train.extend(indices[2 * size:])
    return [data.loc[rng.permutation(indices)].copy() for indices in (train, validation, test)]


def clean(data):
    """Fix the known data problems in a copy of the table."""
    data = data.copy()
    data["inspection_season"] = data["inspection_season"].replace({"sumer": "summer"})
    data["inspection_window"] = data["inspection_window"].replace({"morni7ng": "morning"})
    # Mark the unusual readings as missing. The model fills them in during training.
    data.loc[data["material_flexibility"] > FLEX_LIMIT, "material_flexibility"] = np.nan
    return data


def inputs(data, drop=()):
    """Select the columns the model can use to predict failure."""
    return clean(data).drop(columns=["inspector_id", "failure", *drop])


def preprocessor(columns):
    """Build the data preparation steps for the given input columns."""
    cats = [c for c in CAT if c in columns]
    nums = [c for c in columns if c not in cats]
    # Learn the fill values and scales from the training rows only.
    steps = [("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums)]
    # An unfamiliar category gets zeros in its yes/no columns.
    if cats:
        steps.append(("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cats))
    return ColumnTransformer(steps)


def grid():
    """Generate the settings for all three model types, with labels for the poster tables."""
    # Smaller C values give large model weights a stronger penalty.
    for penalty in ("l2", "l1"):
        for c in (0.01, 0.03, 0.1, 0.3, 1, 3, 10):
            yield ("Logistic regression", f"{penalty.upper()}", f"C={c}",
                   LogisticRegression(C=c, penalty=penalty, solver="liblinear", max_iter=5000, random_state=42))
    # Limit how many splits a tree can make and how few blocks can share a leaf.
    for leaf in (1, 5, 10, 20, 40):
        for depth in (1, 2, 3, 4, 6, 8):
            yield ("Decision tree", f"min leaf {leaf}", f"depth {depth}",
                   DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=42))
    # Try different numbers of hidden units and different penalties on their weights.
    for alpha in (0.01, 0.1, 1, 10, 30, 100):
        for width in (2, 4, 8, 16, 32):
            yield ("Neural network", f"alpha={alpha}", f"{width} units",
                   MLPClassifier(hidden_layer_sizes=(width,), alpha=alpha, activation="tanh",
                                 solver="lbfgs", max_iter=5000, random_state=42))


def main():
    """Run the analysis and save the scores used by the other scripts."""
    raw = pd.read_csv(HERE / "urbandata.csv")
    assert raw["failure"].isin([0, 1]).all() and not raw.duplicated().any()
    train, validation, test = split_by_class(raw)
    # Combine training and validation rows. Each validation round splits these rows again.
    dev = pd.concat([train, validation])
    y_dev, y_test = dev["failure"].to_numpy(), test["failure"].to_numpy()
    res = {"sizes": {"all": len(raw), "dev": len(dev), "test": len(test),
                     "dev_fail": int(y_dev.sum()), "test_fail": int(y_test.sum())}}

    # Count data problems and keep the raw flexibility readings for the histogram.
    res["missing"] = {k: int(v) for k, v in raw.isna().sum().items() if v}
    res["unique"] = {c: int(raw[c].nunique()) for c in raw.columns}
    res["flex_dev_raw"] = dev["material_flexibility"].round(3).tolist()
    res["flex_errors"] = {"value": float(raw.loc[raw.material_flexibility > FLEX_LIMIT, "material_flexibility"].iloc[0]),
                          "count_all": int((raw.material_flexibility > FLEX_LIMIT).sum()),
                          "count_dev": int((dev.material_flexibility > FLEX_LIMIT).sum()),
                          "next_largest": float(raw.loc[raw.material_flexibility <= FLEX_LIMIT, "material_flexibility"].max())}
    res["label_errors"] = {"sumer": int((raw.inspection_season == "sumer").sum()),
                           "morni7ng": int((raw.inspection_window == "morni7ng").sum())}
    res["rates"] = {c: clean(dev).groupby(c)["failure"].agg(["mean", "size"]).round(4).to_dict("index")
                    for c in CAT + ["inspector_id"]}

    # Use the same 50 splits for every setting so their scores can be compared fairly.
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    X_dev = inputs(dev)
    rows = []
    for family, row, col, model in grid():
        pipe = make_pipeline(preprocessor(X_dev.columns), model)
        s = cross_validate(pipe, X_dev, y_dev, cv=cv, scoring=["f1", "accuracy"])
        rows.append({"family": family, "row": row, "col": col, "f1": s["test_f1"].mean(),
                     "sd": s["test_f1"].std(), "acc": s["test_accuracy"].mean(), "model": model})
        print(f"{family:20s} {row:12s} {col:10s} CV F1 {rows[-1]['f1']:.4f} ± {rows[-1]['sd']:.4f}")
    best = max(rows, key=lambda r: r["f1"])  # If two settings have the same average F1, keep the first.
    res["grid"] = [{k: v for k, v in r.items() if k != "model"} for r in rows]
    res["best"] = {k: v for k, v in best.items() if k != "model"}
    res["family_best"] = {f: max((r for r in rows if r["family"] == f), key=lambda r: r["f1"]) for f in
                          ("Logistic regression", "Decision tree", "Neural network")}
    res["family_best"] = {f: {k: v for k, v in r.items() if k != "model"} for f, r in res["family_best"].items()}
    print("Selected:", best["family"], best["row"], best["col"])

    # Train the chosen model on all development blocks before scoring the test blocks.
    final = make_pipeline(preprocessor(X_dev.columns), clone(best["model"])).fit(X_dev, y_dev)
    X_test = inputs(test)
    pred, prob = final.predict(X_test), final.predict_proba(X_test)[:, 1]
    metrics = {"f1": f1_score, "precision": precision_score, "recall": recall_score,
               "accuracy": accuracy_score, "balanced_accuracy": balanced_accuracy_score}
    res["test"] = {k: f(y_test, pred) for k, f in metrics.items()} | {"auc": roc_auc_score(y_test, prob)}
    # Rows show what happened. Columns show whether the model raised an alert.
    res["test"]["cm"] = confusion_matrix(y_test, pred, labels=[0, 1]).tolist()
    rng = np.random.default_rng(42)
    boots = {k: [] for k in ("f1", "recall", "precision", "accuracy")}
    # Sample the test blocks again, allowing repeats, to estimate how much the scores vary.
    for _ in range(5000):
        i = rng.integers(0, len(y_test), len(y_test))
        for k in boots:
            boots[k].append(metrics[k](y_test[i], pred[i]))
    res["test_ci"] = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in boots.items()}
    print("Test:", res["test"], res["test_ci"])

    # Count missed failures and false alarms for each season.
    tclean = clean(test).assign(pred=pred)
    res["test_by_season"] = {s: {"n": len(g), "fail": int(g.failure.sum()), "alerts": int(g.pred.sum()),
                                 "missed": int(((g.failure == 1) & (g.pred == 0)).sum()),
                                 "false_alarm": int(((g.failure == 0) & (g.pred == 1)).sum())}
                             for s, g in tclean.groupby("inspection_season")}

    names = final[0].get_feature_names_out()
    coef = final[-1].coef_[0]
    # A weight of zero means the model does not use that input.
    res["coef"] = sorted(([n.split("__")[1], float(c)] for n, c in zip(names, coef)), key=lambda t: -abs(t[1]))

    # Each block gets ten risk estimates from models trained on other blocks.
    oof = np.zeros(len(dev))
    for r in range(10):
        oof += cross_val_predict(make_pipeline(preprocessor(X_dev.columns), clone(best["model"])), X_dev, y_dev,
                                 cv=StratifiedKFold(5, shuffle=True, random_state=r), method="predict_proba")[:, 1]
    oof_pred = (oof / 10 >= 0.5).astype(int)
    dclean = clean(dev).assign(pred=oof_pred)
    # Compare missed failures and false alarms across seasons and inspectors.
    def group_errors(col):
        out = {}
        for k, g in dclean.groupby(col):
            pos, neg = g[g.failure == 1], g[g.failure == 0]
            out[str(k)] = {"n": len(g), "fail_rate": float(g.failure.mean()),
                           "recall": float((pos.pred == 1).mean()) if len(pos) else None,
                           "fpr": float((neg.pred == 1).mean()) if len(neg) else None,
                           "error": float((g.pred != g.failure).mean())}
        return out
    res["oof_by_season"] = group_errors("inspection_season")
    res["oof_by_inspector"] = group_errors("inspector_id")

    # Remove inputs and repeat the same comparisons to see how much the scores change.
    def cv_f1(model, drop=()):
        X = inputs(dev, drop)
        return float(cross_validate(make_pipeline(preprocessor(X.columns), clone(model)), X, y_dev, cv=cv,
                                    scoring="f1")["test_score"].mean())
    nums = [c for c in X_dev.columns if c not in CAT]
    res["ablation"] = {
        "all inputs": best["f1"],
        "without season": cv_f1(best["model"], ("inspection_season",)),
        "season only": cv_f1(best["model"], tuple(nums) + ("inspection_window",)),
        "without window": cv_f1(best["model"], ("inspection_window",)),
        "with inspector_id": None,
    }
    # Give each inspector a yes/no column to test whether knowing their identity helps.
    Xi = clean(dev).drop(columns=["failure"]).assign(inspector_id=lambda d: d.inspector_id.astype(str))
    pre_i = ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
                               ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT + ["inspector_id"])])
    res["ablation"]["with inspector_id"] = float(cross_validate(make_pipeline(pre_i, clone(best["model"])), Xi, y_dev,
                                                               cv=cv, scoring="f1")["test_score"].mean())
    res["drop_one"] = {c: cv_f1(best["model"], (c,)) for c in X_dev.columns}
    num_dev = clean(dev).select_dtypes("number")
    res["corr_dev"] = {"precip_failure": float(num_dev["recent_precipitation"].corr(num_dev["failure"])),
                       "precip_density": float(num_dev["recent_precipitation"].corr(num_dev["asset_density"]))}
    tree = make_pipeline(preprocessor(X_dev.columns),
                         DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=42)).fit(X_dev, y_dev)
    res["tree2_rules"] = export_text(tree[-1], feature_names=list(tree[0].get_feature_names_out()))
    # Convert the first tree split back to the units used in the data.
    scaler = tree[0].named_transformers_["numeric"][-1]
    i = nums.index("surface_debris")
    res["debris_split_raw"] = float(tree[-1].tree_.threshold[0] * scaler.scale_[i] + scaler.mean_[i])
    print(json.dumps(res["ablation"], indent=1))
    print(json.dumps({"drop_one": res["drop_one"], "corr": res["corr_dev"], "coef": res["coef"]}, indent=1))
    print(res["tree2_rules"])

    # Save the results for the evaluation and poster scripts.
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
