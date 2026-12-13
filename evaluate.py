"""Use development blocks to check how the model behaves across inspectors, seasons and alert thresholds.

Run after analyse.py. The checks are saved in poster_evidence/evidence.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
# Use the same data split and preparation steps as the main analysis.
from analyse import CAT, clean, grid, inputs, preprocessor, split_by_class

HERE = Path(__file__).resolve().parent
OUT = HERE / "poster_evidence"


def binary_counts(truth, predictions):
    """Count the four kinds of outcome, then compute F1, recall and the false alarm rate.

    tn: correct no-alert, fp: false alarm, fn: missed failure, tp: caught failure."""
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel().tolist()
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def fast_f1(truth, predictions):
    """Calculate F1 from the number of alerts, actual failures and failures caught."""
    hits = np.count_nonzero((truth == 1) & (predictions == 1))
    total = np.count_nonzero(truth) + np.count_nonzero(predictions)
    return 2 * hits / total if total else 0.0


def transform_fold(x, train, validation):
    """Fit the preparation steps on the training rows only, then apply them to both sets."""
    transform = preprocessor(x.columns)
    return transform.fit_transform(x.iloc[train]), transform.transform(x.iloc[validation])


def compare_on_folds(settings, x, y, splits):
    """Score every setting on every fold. Returns F1 with one row per fold and one column per setting."""
    scores = []
    for train, validation in splits:
        # Prepare each split once so every setting sees the same data.
        x_train, x_val = transform_fold(x, train, validation)
        fold_scores = []
        for _, _, _, estimator in settings:
            model = clone(estimator).fit(x_train, y[train])
            fold_scores.append(fast_f1(y[validation], model.predict(x_val)))
        scores.append(fold_scores)
    return np.array(scores)


def nested_search(x, y, settings):
    """Choose settings on one group of blocks, then score the winner on blocks kept aside."""
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    predictions = np.empty_like(y)
    coverage = np.zeros(len(y), dtype=int)
    folds = []
    for fold_no, (train, validation) in enumerate(outer.split(x, y), start=1):
        # Set one group aside. Use the remaining blocks to choose the model settings.
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        x_inner, y_inner = x.iloc[train], y[train]
        scores = compare_on_folds(settings, x_inner, y_inner, inner.split(x_inner, y_inner))
        inner_means = scores.mean(axis=0)
        winner = int(inner_means.argmax())
        family, row, col, model = settings[winner]
        x_train, x_val = transform_fold(x, train, validation)
        predictions[validation] = clone(model).fit(x_train, y[train]).predict(x_val)
        coverage[validation] += 1
        # Flagging every block gives a simple score to compare the winner against.
        outer_scores = binary_counts(y[validation], predictions[validation])
        folds.append({
            "outer_fold": fold_no, "n_outer_train": len(train), "n_outer_validation": len(validation),
            "winner": {"family": family, "row": row, "col": col},
            "inner_mean_f1": float(inner_means[winner]), "outer": outer_scores,
            "all_alert_f1": fast_f1(y[validation], np.ones(len(validation), dtype=int)),
        })
        print(f"Nested fold {fold_no}: {family} {row} {col}; outer F1 {outer_scores['f1']:.3f}", flush=True)
    assert (coverage == 1).all()
    return {
        "design": "One stratified 5-fold outer run (seed 2026); each outer training subset independently searches the fixed 74-setting grid using one stratified 5-fold inner run (seed 42). Winner refitted on the whole outer training subset.",
        "candidate_count": len(settings),
        "outer_mean_f1": float(np.mean([f["outer"]["f1"] for f in folds])),
        "all_alert_outer_mean_f1": float(np.mean([f["all_alert_f1"] for f in folds])),
        "pooled_outer": binary_counts(y, predictions),
        "all_alert_pooled": binary_counts(y, np.ones_like(y)),
        "folds": folds,
    }


def inspector_sensitivity(dev, y, model):
    """Check whether the model works for inspectors it has not seen, by holding out one inspector at a time."""
    groups = dev["inspector_id"].to_numpy()
    seasons = clean(dev)["inspection_season"].to_numpy()
    # Test on one inspector’s blocks and train on the other inspectors’ blocks.
    group_folds = list(LeaveOneGroupOut().split(dev, y, groups))
    results = {}
    for scenario, drop in (("with_season", ()), ("without_season", ("inspection_season",))):
        x = inputs(dev, drop)
        predictions = np.empty_like(y)
        coverage = np.zeros(len(y), dtype=int)
        per_inspector = {}
        for train, test in group_folds:
            assert not (set(groups[train]) & set(groups[test]))
            x_train, x_val = transform_fold(x, train, test)
            predictions[test] = clone(model).fit(x_train, y[train]).predict(x_val)
            coverage[test] += 1
            per_inspector[str(groups[test[0]])] = binary_counts(y[test], predictions[test])
        assert (coverage == 1).all()
        # Combine predictions for the overall score, then check each group separately.
        results[scenario] = {
            "pooled": binary_counts(y, predictions),
            "each_inspector": per_inspector,
            "each_season": {s: binary_counts(y[seasons == s], predictions[seasons == s])
                            for s in sorted(set(seasons))},
        }
    return {
        "design": "Leave one entire inspector out, excluding inspector ID from the predictors. All 364 development blocks receive one prediction in each scenario. Fixed L1 logistic specification selected previously on these development data; this tests sensitivity to grouping and season, not an external evaluation.",
        "n_inspectors": len(group_folds),
        **results,
    }


def compare_finalists(x, y, settings, saved):
    """Compare the best setting of each family on the same 50 folds, one fold at a time."""
    lookup = {setting[:3]: setting for setting in settings}
    finalists = [lookup[(family, result["row"], result["col"])]
                 for family, result in saved["family_best"].items()]
    repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    scores = compare_on_folds(finalists, x, y, repeated.split(x, y))
    mean_scores = scores.mean(axis=0)
    # Compare the finalists on the same blocks in each round.
    for f, mean in zip(finalists, mean_scores):
        np.testing.assert_allclose(mean, saved["family_best"][f[0]]["f1"], atol=1e-10)
    winner_index = next(i for i, setting in enumerate(finalists) if setting[0] == saved["best"]["family"])
    # Count wins, ties and losses to see how consistently one model scores higher.
    comparisons = {}
    for i, finalist in enumerate(finalists):
        if i == winner_index:
            continue
        diff = scores[:, winner_index] - scores[:, i]
        comparisons[finalist[0]] = {
            "mean_f1_difference": float(np.mean(diff)),
            "higher_folds": int(np.sum(diff > 1e-12)),
            "tied_folds": int(np.sum(np.abs(diff) <= 1e-12)),
            "lower_folds": int(np.sum(diff < -1e-12)),
        }
    return {"design": "Descriptive paired comparisons using the same 50 original validation folds and the previously selected winner in each family. Folds overlap and the settings were selected on these data; counts are not a significance test.", "selected_family": saved["best"]["family"], "comparisons": comparisons}


def flexibility_sensitivity(dev, y, selected, original_f1):
    """Re-score the chosen model with the two flexibility outliers kept, to see whether removing them mattered."""
    # Compare the same model with the two unusual readings kept and with them treated as missing.
    cleaned = inputs(dev)
    retained = cleaned.copy()
    retained["material_flexibility"] = dev["material_flexibility"]
    n_changed = int((cleaned["material_flexibility"].isna() & retained["material_flexibility"].notna()).sum())
    assert n_changed == 2
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    scores = compare_on_folds([("Logistic regression", "L1", "C=0.3", selected)], retained, y, cv.split(retained, y))
    return {
        "design": "Re-run the fixed logistic model on the identical 50 development validation folds with the two flagged flexibility readings retained. All other cleaning, imputation, scaling and features match the original analysis.",
        "n_restored": n_changed, "cleaned_mean_f1": original_f1,
        "retained_mean_f1": float(scores.mean()),
        "development_max_below_limit": float(cleaned["material_flexibility"].max()),
        "restored_value": float(retained.loc[cleaned["material_flexibility"].isna() & retained["material_flexibility"].notna(), "material_flexibility"].iloc[0]),
    }

SEASON_ORDER = {"winter": 1, "spring": 2, "summer": 3, "autumn": 4}


def close(a, b, path=""):
    """Check that two sets of results match, allowing for small rounding differences."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert abs(a - b) < 1e-9, (path, a, b)
    else:
        assert a == b, (path, a, b)


def main():
    """Run every check on the development blocks and save the results to poster_evidence/evidence.json."""
    saved = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    old_path = OUT / "evidence.json"
    old = json.loads(old_path.read_text(encoding="utf-8")) if old_path.exists() else None
    data = pd.read_csv(HERE / "urbandata.csv")
    train, validation, _ = split_by_class(data)          # Reserve the test blocks for the main analysis. These checks use development blocks.
    dev = pd.concat([train, validation])
    y = dev["failure"].to_numpy()
    assert len(dev) == 364 and y.sum() == 134
    x, settings = inputs(dev), list(grid())
    best = saved["best"]
    lookup = {s[:3]: s[3] for s in settings}
    selected = lookup[(best["family"], best["row"], best["col"])]
    finalists = {f: lookup[(f, r["row"], r["col"])] for f, r in saved["family_best"].items()}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    ev = {"note": "Development blocks only. The 92 test blocks are not loaded."}

    with threadpool_limits(limits=1):
        group = inspector_sensitivity(dev, y, selected)
        paired = compare_finalists(x, y, settings, saved)
        flex = flexibility_sensitivity(dev, y, selected, best["f1"])
        nested = nested_search(x, y, settings)
        # Check that rerunning the analysis reproduces the saved results.
        if old:
            close(group, old["leave_one_inspector_out"], "group")
            close(paired, old["finalist_comparison"], "paired")
            close(flex, old["flexibility_sensitivity"], "flex")
            close(nested, old["nested_selection"], "nested")
            print("saved evidence reproduced exactly", flush=True)
        ev.update(nested_selection=nested, finalist_comparison=paired,
                  leave_one_inspector_out=group, flexibility_sensitivity=flex)

        # Compare the best setting from each model family across the same 50 splits.
        fam = {}
        for f, m in finalists.items():
            s = cross_validate(make_pipeline(preprocessor(x.columns), clone(m)), x, y, cv=cv,
                               scoring=["f1", "recall", "precision", "roc_auc", "accuracy"])
            fam[f] = {k[5:]: [float(v.mean()), float(v.std())] for k, v in s.items() if k.startswith("test_")}
            close(fam[f]["f1"][0], saved["family_best"][f]["f1"], f)
        ev["finalists_cv"] = fam
        print(json.dumps(fam, indent=1), flush=True)

        # Blocks in the same tree leaf all receive the same risk score.
        tree = make_pipeline(preprocessor(x.columns), clone(finalists["Decision tree"])).fit(x, y)
        ev["tree_distinct_scores"] = sorted({round(float(p), 4) for p in tree.predict_proba(x)[:, 1]})

        # Check how the score changes when seasons are numbered from 1 to 4.
        xo = x.assign(inspection_season=clean(dev)["inspection_season"].map(SEASON_ORDER))
        nums = [c for c in xo.columns if c != "inspection_window"]
        pre_o = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
            ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                       OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ["inspection_window"])])
        ev["season_as_number_f1"] = float(cross_validate(make_pipeline(pre_o, clone(selected)), xo, y, cv=cv,
                                                          scoring="f1")["test_score"].mean())
        ev["season_as_categories_f1"] = best["f1"]

        # Remove one of two closely related inputs and see whether the model uses the other.
        num = clean(dev).select_dtypes("number").drop(columns=["inspector_id"])
        ev["corr"] = {"flex_debris": float(num["material_flexibility"].corr(num["surface_debris"])),
                      "flex_failure": float(num["material_flexibility"].corr(num["failure"])),
                      "debris_failure": float(num["surface_debris"].corr(num["failure"]))}
        subs = {}
        for name, drop in (("all", ()), ("without_debris", ("surface_debris",)),
                           ("without_density", ("asset_density",))):
            xd = inputs(dev, drop)
            p = make_pipeline(preprocessor(xd.columns), clone(selected))
            f1 = float(cross_validate(p, xd, y, cv=cv, scoring="f1")["test_score"].mean())
            p.fit(xd, y)
            w = {n.split("__")[1]: float(c) for n, c in zip(p[0].get_feature_names_out(), p[-1].coef_[0]) if abs(c) > 1e-9}
            subs[name] = {"f1": f1, "weights": w}
        ev["substitution"] = subs
        print(json.dumps({"corr": ev["corr"], "subs": subs, "ordinal": ev["season_as_number_f1"]}, indent=1), flush=True)

        # Average each block’s ten risk estimates before trying different alert thresholds.
        oof = np.mean([cross_val_predict(make_pipeline(preprocessor(x.columns), clone(selected)), x, y,
                                         cv=StratifiedKFold(5, shuffle=True, random_state=r),
                                         method="predict_proba")[:, 1] for r in range(10)], axis=0)
        ev["thresholds"] = {}
        for t in (0.5, 0.4, 0.3, 0.2):
            a = oof >= t
            tp, fp = int((a & (y == 1)).sum()), int((a & (y == 0)).sum())
            ev["thresholds"][str(t)] = {"caught": tp, "false_alarms": fp, "alerts": int(a.sum()),
                                        "f1": 2 * tp / (a.sum() + y.sum())}

        final = make_pipeline(preprocessor(x.columns), clone(selected)).fit(x, y)
        # Keep the measurements and inspection time fixed so only the season changes.
        base = clean(dev).drop(columns=["failure", "inspector_id"])
        typical = {c: base[c].median() for c in base.columns if c not in CAT} | {"inspection_window": "morning"}
        rows = pd.DataFrame([typical | {"inspection_season": s} for s in SEASON_ORDER])[x.columns]
        ev["typical_block_risk"] = dict(zip(SEASON_ORDER, map(float, final.predict_proba(rows)[:, 1])))
        weights = {n.split("__")[1]: c for n, c in zip(final[0].get_feature_names_out(), final[-1].coef_[0])}
        close({k: float(v) for k, v in weights.items()}, dict(saved["coef"]), "final weights")
        # Save the starting value used to work out a prediction from the model weights.
        ev["intercept"] = float(final[-1].intercept_[0])

        # Round readings to two decimal places before counting distinct values.
        m = dev["moisture_stress"].dropna().to_numpy()
        ev["moisture_steps"] = {"step": 0.01, "all_multiples": bool(np.allclose(m * 100, np.round(m * 100))),
                                "distinct": int(np.unique(np.round(m, 2)).size)}

        cd = clean(dev)
        night = cd["inspection_window"] == "night"
        ev["night_vs_day"] = {}
        for season in SEASON_ORDER:
            in_season = cd["inspection_season"] == season
            ev["night_vs_day"][season] = {"night": float(cd.loc[night & in_season, "failure"].mean()),
                                          "day": float(cd.loc[~night & in_season, "failure"].mean()),
                                          "n_night": int((night & in_season).sum()),
                                          "n_day": int((~night & in_season).sum())}

        # Shuffle inspection times within each season to test whether chance could explain the night-time difference.
        seasons_arr, fail_arr, night_arr = cd["inspection_season"].to_numpy(), cd["failure"].to_numpy(), night.to_numpy()
        groups = [np.where(seasons_arr == season)[0] for season in SEASON_ORDER]

        # A negative value means fewer night-time failures than expected.
        def night_excess(flags):
            return sum(fail_arr[g][flags[g]].sum() - flags[g].sum() * fail_arr[g].mean() for g in groups)

        observed = night_excess(night_arr)
        perm_rng, n_perm, as_extreme = np.random.default_rng(0), 20000, 0
        for _ in range(n_perm):
            shuffled = night_arr.copy()
            for g in groups:
                shuffled[g] = perm_rng.permutation(night_arr[g])
            as_extreme += night_excess(shuffled) <= observed
        ev["night_permutation"] = {"excess_failures": float(observed), "n_perm": n_perm, "seed": 0,
                                   "p_one_sided": as_extreme / n_perm, "p_two_sided": min(1.0, 2 * as_extreme / n_perm)}

        raw_inputs = dev.drop(columns=["failure"])
        ev["missing_dev"] = {"cells": int(raw_inputs.isna().sum().sum()),
                             "columns": int((raw_inputs.isna().sum() > 0).sum())}

    # Save the group sizes used in the poster’s training and validation diagram.
    sizes = sorted({len(v) for _, v in StratifiedKFold(5).split(x, y)})
    ev["fold_sizes"] = {"validate": sizes, "train": [len(dev) - s for s in sizes]}
    OUT.mkdir(exist_ok=True)
    (OUT / "evidence.json").write_text(json.dumps(ev, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: ev[k] for k in ("tree_distinct_scores", "thresholds", "typical_block_risk", "fold_sizes",
                                         "season_as_number_f1")}, indent=1))


if __name__ == "__main__":
    main()
