"""Gradient boosting on the Module 3 role-family task, compared posting by posting with AdaBoost (Module 4).

Same three classes, the same 1,159 postings and 927/232 split (text_nb.split_rows), and exactly the data
AdaBoost's tabular model saw: tree 1's nine features from role_dt.tabular_frame, encoded and median-imputed by
role_dt.tabular_encoder inside the pipeline (222 columns when fitted on the 927 training rows). title,
seniority and is_near_dup are never used.

The model is scikit-learn's GradientBoostingClassifier. Each round fits one small regression tree per class
(three trees for three classes) to the negative gradient of the log loss, and adds it, shrunk by the
learning rate, to that class's running score. learning_rate and max_depth are tuned by stratified 5-fold CV
on the training rows (the Module 3 folds), scored on accuracy. Each fold's model is grown once to MAX_ROUNDS
and scored after every round (staged_predict), so CV accuracy is known at every round count: a model
stopped after k rounds is the first k rounds of a longer one. The selected (learning_rate, max_depth,
rounds) is the best mean CV accuracy over all of them; ties go to fewer rounds, then shallower trees, then
the smaller learning rate.

The selected setting is refitted on the 927 training rows and scored once on the 232 test rows, then
compared posting by posting with AdaBoost on the same rows. role_adaboost.py saves no per-posting
predictions, so AdaBoost is refitted through role_adaboost.fit_tabular with its saved CV curve
(results/adaboost_cv_curve.csv), and must reproduce its published test accuracy.

Output: results/gbm_report.txt; results/gbm_cv_curve.csv with mean CV accuracy, its sd and mean
training-fold accuracy at every round for every learning rate and depth; figures/gb_cv_curve.png,
gb_confusion.png and gb_vs_adaboost.png, each with a thumbnail in figures/thumbs/.

usage: python src/role_gbm.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from scipy.stats import binomtest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

try:
    from src import role_adaboost as ra
    from src import role_dt as dt
    from src import text_nb as nb
    from src.plotstyle import PALETTE, apply_style, save
except ImportError:
    import role_adaboost as ra
    import role_dt as dt
    import text_nb as nb
    from plotstyle import PALETTE, apply_style, save

REPORT_PATH = nb.tc.ROOT / "results" / "gbm_report.txt"
CURVE_PATH = nb.tc.ROOT / "results" / "gbm_cv_curve.csv"
CLASSES, SHORT, SEED = ra.CLASSES, ra.SHORT, ra.SEED
RATES = [0.025, 0.05, 0.1, 0.25, 0.5]
DEPTHS = [1, 2, 3]
MAX_ROUNDS = 1500  # AdaBoost's largest round count
TABLE_ROUNDS = ra.TABULAR_ROUNDS  # round counts shown in the report's CV tables
PLATEAU_TOL = ra.PLATEAU_TOL
ADABOOST_PUBLISHED = 0.8664  # AdaBoost's test accuracy in results/adaboost_report.txt
EXPECTED_COLUMNS = 222  # AdaBoost's encoded column count (results/adaboost_report.txt)
GB, ADA = "gradient boosting", "AdaBoost"
COLORS = {GB: PALETTE[2], ADA: PALETTE[3]}  # AdaBoost keeps the colour it has on the AdaBoost page
MUTED, TEXT_COLOR = ra.MUTED, ra.TEXT_COLOR


# ---------------------------------------------------------------- models

def booster(n_estimators: int, learning_rate: float, max_depth: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                                      random_state=SEED)


def gbm_model(n_estimators: int, learning_rate: float, max_depth: int) -> Pipeline:
    """role_dt's tree-1 encoder, as in role_adaboost.tabular_model, followed by gradient boosting."""
    return Pipeline([("features", dt.tabular_encoder(dt.TREES["tree1"][1])),
                     ("gb", booster(n_estimators, learning_rate, max_depth))])


def cv_folds(X: pd.DataFrame, y: pd.Series, train: np.ndarray) -> list:
    """The stratified folds of the training rows (the Module 3 folds), as positions within the training rows."""
    return list(StratifiedKFold(nb.CV_FOLDS, shuffle=True, random_state=nb.SPLIT_SEED).split(X.iloc[train],
                                                                                            y.iloc[train]))


def staged_cv(X: pd.DataFrame, y: pd.Series, train: np.ndarray) -> pd.DataFrame:
    """Mean CV and training-fold accuracy after every round, for every learning rate and depth."""
    folds = cv_folds(X, y, train)
    Xt, yt = X.iloc[train], y.iloc[train]
    frames = []
    for depth in DEPTHS:
        for rate in RATES:
            val, fit = [], []
            for f_tr, f_va in folds:
                model = gbm_model(MAX_ROUNDS, rate, depth).fit(Xt.iloc[f_tr], yt.iloc[f_tr])
                gb = model.named_steps["gb"]
                for idx, store in [(f_va, val), (f_tr, fit)]:
                    feats = model.named_steps["features"].transform(Xt.iloc[idx])
                    store.append([accuracy_score(yt.iloc[idx], p) for p in gb.staged_predict(feats)])
            val, fit = np.array(val), np.array(fit)
            rounds = np.arange(1, MAX_ROUNDS + 1)
            frames.append(pd.DataFrame({"learning_rate": rate, "max_depth": depth, "n_estimators": rounds,
                                        "n_trees": rounds * len(CLASSES), "cv_mean": val.mean(axis=0),
                                        "cv_sd": val.std(axis=0), "cv_train_mean": fit.mean(axis=0)}))
    return pd.concat(frames, ignore_index=True)


def load_curve() -> pd.DataFrame:
    """The saved CV curve (results/gbm_cv_curve.csv), for a caller that should not repeat the grid."""
    return pd.read_csv(CURVE_PATH)


def select(curve: pd.DataFrame) -> pd.Series:
    """Best mean CV accuracy; ties go to fewer rounds, then shallower trees, then the smaller learning rate."""
    best = curve[np.isclose(curve["cv_mean"], curve["cv_mean"].max())]
    return best.sort_values(["n_estimators", "max_depth", "learning_rate"]).iloc[0]


def evaluate(model: Pipeline, X, y, train, test) -> dict:
    return ra.evaluate(model, X, y, train, test)


def adaboost_reference(df: pd.DataFrame, y: pd.Series, train: np.ndarray, test: np.ndarray) -> dict:
    """AdaBoost (and tree 1) refitted through role_adaboost with its saved curve, on the same split."""
    fit = ra.fit_tabular(df, y, train, test, ra.load_curves()[ra.TABULAR])
    assert round(fit["ada"]["accuracy"], 4) == ADABOOST_PUBLISHED, fit["ada"]["accuracy"]
    return fit


# ---------------------------------------------------------------- report

def setup_lines(n_columns: int, n_train: int, n_test: int) -> list[str]:
    return [(f"features: tree 1's nine columns {', '.join(dt.TREES['tree1'][1])}; encoded by role_dt.tabular_encoder "
             f"inside the pipeline, so every CV fold refits it; {n_columns} columns when fitted on the {n_train} "
             "training rows"),
            (f"split: text_nb.split_rows, {n_train} training and {n_test} test postings, the split role_adaboost.py "
             "and the Module 3 trees use"),
            (f"model: GradientBoostingClassifier (log loss; one regression tree per class per round, so "
             f"{len(CLASSES)} trees a round), random_state {SEED}"),
            (f"grid: learning_rate {RATES} x max_depth {DEPTHS}; each fold's model grown once to {MAX_ROUNDS:,} rounds "
             f"and scored after every round (staged_predict); stratified {nb.CV_FOLDS}-fold CV on the {n_train} "
             "training rows, accuracy"),
            ("selection: best mean CV accuracy over every (learning rate, depth, rounds); ties go to fewer rounds, then "
             "shallower trees, then the smaller learning rate")]


def surface_lines(curve: pd.DataFrame) -> list[str]:
    out = []
    for depth in DEPTHS:
        g = curve[(curve["max_depth"] == depth) & curve["n_estimators"].isin(TABLE_ROUNDS)]
        for col, title in [("cv_mean", "mean CV accuracy"), ("cv_train_mean", "training-fold accuracy")]:
            piv = g.pivot(index="n_estimators", columns="learning_rate", values=col)
            out += [f"max_depth {depth}, {title} (rows rounds, columns learning_rate):",
                    piv.to_string(float_format="{:.4f}".format), ""]
    out.append("each curve over every round count (first within: the first round whose CV accuracy is within "
               f"{PLATEAU_TOL} of the curve's own peak; the curve need not stay there):")
    for (depth, rate), c in curve.groupby(["max_depth", "learning_rate"]):
        peak = c.loc[c["cv_mean"].idxmax()]
        first = c[c["cv_mean"] >= peak["cv_mean"] - PLATEAU_TOL].iloc[0]
        last = c.iloc[-1]
        out.append(f"  depth {depth}, learning_rate {rate:g}: peak {peak['cv_mean']:.4f} at {int(peak['n_estimators'])} "
                   f"rounds; first within {PLATEAU_TOL} at {int(first['n_estimators'])}; at {int(last['n_estimators'])} "
                   f"rounds {last['cv_mean']:.4f} (training folds {last['cv_train_mean']:.4f})")
    return out


def neighbourhood_lines(curve: pd.DataFrame, sel: pd.Series) -> list[str]:
    """CV accuracy at the selected point and at its neighbours in learning rate, depth and rounds."""
    rate, depth, rounds = float(sel["learning_rate"]), int(sel["max_depth"]), int(sel["n_estimators"])

    def at(r, d, n):
        row = curve[(curve["learning_rate"] == r) & (curve["max_depth"] == d) & (curve["n_estimators"] == n)]
        return f"{row['cv_mean'].iloc[0]:.4f}" if len(row) else "n/a"

    i, j = RATES.index(rate), DEPTHS.index(depth)
    rates = [RATES[k] for k in (i - 1, i, i + 1) if 0 <= k < len(RATES)]
    depths = [DEPTHS[k] for k in (j - 1, j, j + 1) if 0 <= k < len(DEPTHS)]
    steps = [n for n in (rounds - 100, rounds - 50, rounds - 25, rounds - 10, rounds, rounds + 10, rounds + 25,
                         rounds + 50, rounds + 100) if 1 <= n <= MAX_ROUNDS]
    same = curve[(curve["learning_rate"] == rate) & (curve["max_depth"] == depth)].set_index("n_estimators")["cv_mean"]
    window = same.loc[max(1, rounds - 50):min(MAX_ROUNDS, rounds + 50)]
    return [(f"selected: learning_rate {rate:g}, max_depth {depth}, {rounds} rounds ({rounds * len(CLASSES)} trees); "
             f"CV accuracy {sel['cv_mean']:.4f} (sd {sel['cv_sd']:.4f}); training folds {sel['cv_train_mean']:.4f}"),
            "  neighbouring learning rates (same depth and rounds): "
            + ", ".join(f"{r:g} {at(r, depth, rounds)}" for r in rates),
            "  neighbouring depths (same learning rate and rounds): "
            + ", ".join(f"depth {d} {at(rate, d, rounds)}" for d in depths),
            "  neighbouring round counts (same learning rate and depth): "
            + ", ".join(f"{n} {at(rate, depth, n)}" for n in steps),
            (f"  within 50 rounds either side: CV accuracy ranges {window.min():.4f} to {window.max():.4f}, mean "
             f"{window.mean():.4f}; {int((window >= sel['cv_mean'] - PLATEAU_TOL).sum())} of {len(window)} round counts "
             f"within {PLATEAU_TOL} of the selected value")]


def fold_count_lines(X: pd.DataFrame, y: pd.Series, train: np.ndarray, curve: pd.DataFrame,
                     sel: pd.Series) -> list[str]:
    """Correct predictions in each CV fold for the selected setting and every setting tied with it, each at its
    fewest tied rounds, so the CV accuracy can be checked as counts.

    The mean CV accuracy averages the five fold accuracies, so each posting counts 1 / (its fold's size): two
    settings with the same total of correct postings can differ in the last decimal places when the folds differ
    in size. Each refit is checked against the saved curve.
    """
    folds = cv_folds(X, y, train)
    Xt, yt = X.iloc[train], y.iloc[train]
    sizes = [len(va) for _, va in folds]
    tied = curve[np.isclose(curve["cv_mean"], curve["cv_mean"].max())]
    firsts = tied.sort_values("n_estimators").groupby(["learning_rate", "max_depth"], sort=False).head(1)
    out = [(f"per-fold counts for the selected setting and every setting tied with it (np.isclose to the best mean "
            f"CV accuracy), each at its fewest tied rounds; the {len(folds)} folds hold "
            f"{', '.join(map(str, sizes))} of the {sum(sizes)} training postings:")]
    for _, row in firsts.iterrows():
        rate, depth, rounds = float(row["learning_rate"]), int(row["max_depth"]), int(row["n_estimators"])
        right = []
        for f_tr, f_va in folds:
            model = gbm_model(rounds, rate, depth).fit(Xt.iloc[f_tr], yt.iloc[f_tr])
            right.append(int((model.predict(Xt.iloc[f_va]) == yt.iloc[f_va]).sum()))
        mean = float(np.mean(np.array(right) / np.array(sizes)))
        assert abs(mean - row["cv_mean"]) < 5e-7, (rate, depth, rounds, mean, row["cv_mean"])
        same = (rate, depth, rounds) == (float(sel["learning_rate"]), int(sel["max_depth"]), int(sel["n_estimators"]))
        out.append(f"  {'selected' if same else 'tied'}: learning_rate {rate:g}, max_depth {depth}, {rounds} rounds: "
                   f"right {', '.join(map(str, right))} = {sum(right)} of {sum(sizes)}; mean of the fold accuracies "
                   f"{mean:.6f}, as in the saved curve")
    small, large = min(sizes), max(sizes)
    if small != large:
        out.append(f"  one right posting moved from a {large}-posting fold to a {small}-posting fold raises the mean by "
                   f"(1/{small} - 1/{large}) / {len(folds)} = {(1 / small - 1 / large) / len(folds):.7f}")
    return out


def importance_lines(model: Pipeline, n: int = 15) -> list[str]:
    names = dt.feature_names(model)
    imp = pd.Series(model.named_steps["gb"].feature_importances_, index=names)
    by_source = imp.groupby([dt.source_feature(c) for c in imp.index]).sum().sort_values(ascending=False)
    used = int((imp > 0).sum())
    return [(f"feature importance (share of the impurity decrease across all trees, one-hot columns summed back to "
             f"their source feature); {used} of {len(imp)} encoded columns are used by at least one tree"),
            "by input column: " + ", ".join(f"{c} {v:.3f}" for c, v in by_source.items()),
            f"top {n} encoded columns:", imp.sort_values(ascending=False).head(n).to_string(float_format="{:.4f}".format)]


def confusion_check_lines(res: dict, y_test: pd.Series) -> list[str]:
    cm = res["confusion"]
    sums = cm.sum(axis=1)
    expected = y_test.value_counts().reindex(CLASSES)
    acc = np.trace(cm.to_numpy()) / cm.to_numpy().sum()
    return [(f"confusion matrix row sums {dict(zip(sums.index, sums.astype(int)))}; test support "
             f"{dict(zip(expected.index, expected.astype(int)))}; equal: {sums.tolist() == expected.tolist()}"),
            (f"accuracy from the matrix {np.trace(cm.to_numpy())}/{cm.to_numpy().sum()} = {acc:.4f}; reported "
             f"{res['accuracy']:.4f}; equal: {np.isclose(acc, res['accuracy'])}")]


# ---------------------------------------------------------------- figures

def plot_cv_curve(curve: pd.DataFrame, sel: pd.Series, reference: tuple[str, float], points: int = 90):
    """CV accuracy against rounds, one line per learning rate, one panel per depth (role_adaboost's style)."""
    ramp = LinearSegmentedColormap.from_list("rates", ["#B9B8E4", PALETTE[0], "#1E1D52"])
    colors = {r: ramp(i / (len(RATES) - 1)) for i, r in enumerate(RATES)}
    rate, depth, rounds = float(sel["learning_rate"]), int(sel["max_depth"]), int(sel["n_estimators"])
    keep = set(np.unique(np.geomspace(1, MAX_ROUNDS, points).round().astype(int))) | {rounds}
    # 12.82 in rather than 11: the room the right-hand error axes need, so each panel keeps its plot width
    fig, axes = plt.subplots(1, len(DEPTHS), figsize=(12.82, 5.6), sharey=True)
    for ax, d in zip(axes, DEPTHS):
        shown = curve[(curve["max_depth"] == d) & curve["n_estimators"].isin(keep)]
        for r, c in shown.groupby("learning_rate"):
            ax.plot(c["n_estimators"], c["cv_mean"], color=colors[r], lw=2.4 if (r == rate and d == depth) else 1.5)
        name, value = reference
        ax.axhline(value, color=MUTED, ls=":", lw=1.3)
        if d == DEPTHS[0]:
            ax.text(1.15, value + 0.006, f"{name} {value:.3f}", fontsize=8.5, color=MUTED)
        if d == depth:
            sel_c = shown[shown["learning_rate"] == rate]
            ax.plot(sel_c["n_estimators"], sel_c["cv_train_mean"], color=colors[rate], lw=1.5, ls="--")
            ax.scatter([rounds], [sel["cv_mean"]], s=150, marker="*", color=TEXT_COLOR, zorder=5)
            ax.annotate(f"selected: rate {rate:g}, depth {depth},\n{rounds} rounds, CV {sel['cv_mean']:.3f}",
                        xy=(rounds, sel["cv_mean"]), xytext=(15, 0.655), fontsize=9, color=TEXT_COLOR,
                        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1})
        ax.set_xscale("log")
        ax.set_xlim(1, MAX_ROUNDS)
        ax.set_xlabel("Boosting rounds, log scale")
        ax.set_title(f"max_depth {d}", fontsize=11)
        # the same scale read as error: 0.90 accuracy sits level with 0.10 error
        err = ax.secondary_yaxis("right", functions=(lambda a: 1 - a, lambda e: 1 - e))
        err.set_ylabel("validation error (1 − accuracy)")
    axes[0].set_ylabel("Accuracy, mean over the 5 CV folds")
    handles = [plt.Line2D([], [], color=colors[r], lw=2.2, label=f"{r:g}") for r in RATES]
    handles += [plt.Line2D([], [], color=MUTED, lw=1.5, label="solid: CV folds"),
                plt.Line2D([], [], color=MUTED, lw=1.5, ls="--", label="dashed: training folds (selected)"),
                plt.Line2D([], [], color=MUTED, lw=1.3, ls=":", label=reference[0]),
                plt.Line2D([], [], marker="*", ls="", color=TEXT_COLOR, ms=12, label="selected")]
    fig.legend(handles=handles, title="learning rate", loc="lower center", ncols=len(handles), frameon=False,
               fontsize=8.6, title_fontsize=9.5, bbox_to_anchor=(0.5, -0.01), columnspacing=0.9, handlelength=1.7)
    fig.suptitle("Gradient boosting: cross-validated accuracy as rounds are added (927 training postings)")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def plot_confusion(res: dict, sel: pd.Series, ada: dict):
    notes = [(f"learning rate {float(sel['learning_rate']):g}, max_depth {int(sel['max_depth'])}, "
              f"{int(sel['n_estimators'])} rounds"),
             f"accuracy {res['accuracy']:.1%}, macro F1 {res['macro_f1']:.3f}",
             f"train accuracy {res['train_accuracy']:.1%}",
             f"(AdaBoost: accuracy {ada['accuracy']:.1%}, macro F1 {ada['macro_f1']:.3f})",
             "FD forward_deployed, Sol solutions, SWE software_eng"]
    return ra.plot_confusion(res, f"Gradient boosting (tree 1's tabular features): test set (n = "
                                  f"{int(res['confusion'].to_numpy().sum())})", notes)


def plot_vs_adaboost(gb: dict, ada: dict, y_test: pd.Series):
    """Gradient boosting against AdaBoost: accuracy and recall per class, and the postings only one gets right."""
    names, res = [ADA, GB], {ADA: ada, GB: gb}
    metrics = ["accuracy", *[f"recall {SHORT[c]}" for c in CLASSES]]
    values = {n: [r["accuracy"], *[r["per_class"].loc[c, "recall"] for c in CLASSES]] for n, r in res.items()}
    yv = y_test.to_numpy()
    right = {n: r["pred"] == yv for n, r in res.items()}
    only = {n: [int((right[n] & ~right[o] & (yv == c)).sum()) for c in CLASSES] for n, o in [(ADA, GB), (GB, ADA)]}
    a, b = sum(only[GB]), sum(only[ADA])
    p = binomtest(min(a, b), a + b).pvalue if a + b else 1.0

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1.35, 1]})
    x, w = np.arange(len(metrics)), 0.36
    for j, n in enumerate(names):
        bars = a1.bar(x + (j - 0.5) * w, values[n], w, color=COLORS[n], label=n, zorder=3)
        for bar, v in zip(bars, values[n]):
            a1.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9,
                    color=TEXT_COLOR)
    a1.set_xticks(x, metrics)
    a1.set_ylim(0, 1.12)
    a1.set_ylabel(f"Test-set score ({len(yv)} postings)")
    a1.set_title("Accuracy and recall by role family", fontsize=11.5)
    a1.legend(frameon=False, loc="upper left", ncols=2)
    a1.grid(axis="x", visible=False)

    x2 = np.arange(len(CLASSES))
    for j, n in enumerate(names):
        bars = a2.bar(x2 + (j - 0.5) * w, only[n], w, color=COLORS[n], label=f"right only by {n}", zorder=3)
        for bar, v in zip(bars, only[n]):
            a2.text(bar.get_x() + bar.get_width() / 2, v + 0.25, str(v), ha="center", fontsize=10, color=TEXT_COLOR)
    a2.set_xticks(x2, [SHORT[c] for c in CLASSES])
    a2.yaxis.set_major_locator(MaxNLocator(integer=True))
    a2.set_ylim(0, max(max(v) for v in only.values()) * 1.3 + 1)
    a2.set_ylabel("Test postings")
    a2.set_title(f"Postings only one model gets right: gradient boosting {a}, AdaBoost {b}\n"
                 f"net {a - b:+d} postings ({100 * (a - b) / len(yv):+.1f} points), exact McNemar p = {p:.3f}",
                 fontsize=11)
    a2.legend(frameon=False, loc="upper right")
    a2.grid(axis="x", visible=False)
    fig.suptitle(f"Gradient boosting against AdaBoost: same tabular features, same {len(yv)} test postings")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- main

def split_check_lines(df: pd.DataFrame, train: np.ndarray, test: np.ndarray, ada_fit: dict) -> list[str]:
    """Check a: the split is role_adaboost's, by job ID."""
    ids = df["jobId"].astype(str).to_numpy()
    sub, _ = nb.load_subset()  # loaded again, the way role_adaboost.main loads it
    tr_a, te_a = nb.split_rows(sub["role_family"])
    ids_a = sub["jobId"].astype(str).to_numpy()
    samples = {name: set(pd.read_csv(nb.tc.ROOT / "data" / "samples" / f"{name}.csv", dtype={"jobId": str})["jobId"])
               for name in ("ab_train_sample", "ab_test_sample")}
    tr_ids, te_ids = set(ids[train]), set(ids[test])
    return [(f"training {len(tr_ids)}, test {len(te_ids)}; job IDs equal to the split as role_adaboost.main draws it: "
             f"training {tr_ids == set(ids_a[tr_a])}, test {te_ids == set(ids_a[te_a])}"),
            f"test job IDs also in training: {len(tr_ids & te_ids)}",
            (f"ab_train_sample.csv rows in this training set: {len(samples['ab_train_sample'] & tr_ids)} of "
             f"{len(samples['ab_train_sample'])}; ab_test_sample.csv rows in this test set: "
             f"{len(samples['ab_test_sample'] & te_ids)} of {len(samples['ab_test_sample'])}"),
            (f"AdaBoost refitted on this split reproduces its published test accuracy {ADABOOST_PUBLISHED}: "
             f"{round(ada_fit['ada']['accuracy'], 4) == ADABOOST_PUBLISHED}")]


def main() -> None:
    apply_style()
    df, _ = nb.load_subset()
    y = df["role_family"]
    train, test = nb.split_rows(y)
    X = dt.tabular_frame(df)
    y_test = y.iloc[test]

    curve = staged_cv(X, y, train)
    curve.to_csv(CURVE_PATH, index=False, float_format="%.6f")
    sel = select(curve)
    rate, depth, rounds = float(sel["learning_rate"]), int(sel["max_depth"]), int(sel["n_estimators"])
    model = gbm_model(rounds, rate, depth).fit(X.iloc[train], y.iloc[train])
    res = evaluate(model, X, y, train, test)
    n_columns = len(dt.feature_names(model))

    ada_fit = adaboost_reference(df, y, train, test)
    ada = ada_fit["ada"]
    n_ada_columns = len(dt.feature_names(ada_fit["model"]))

    checks = {"a. split": split_check_lines(df, train, test, ada_fit),
              "b. encoded columns": [(f"gradient boosting {n_columns}; AdaBoost {n_ada_columns}; expected "
                                      f"{EXPECTED_COLUMNS}; all equal: {n_columns == n_ada_columns == EXPECTED_COLUMNS}")],
              "d. selection neighbourhood": neighbourhood_lines(curve, sel),
              "e. confusion matrix": confusion_check_lines(res, y_test)}

    report = ["GRADIENT BOOSTING: role family (forward_deployed / solutions / software_eng)",
              "Module 3 subset (1,159 postings), Module 3 split (927 training, 232 test); fitted on training rows only, "
              "scored once on the test rows. Never used as features: "
              + ", ".join(c for c in dt.EXCLUDED if c != "role_family") + ".",
              "", "=" * 100, "1. SETUP", *setup_lines(n_columns, len(train), len(test)),
              "", "=" * 100, "2. CROSS-VALIDATION OVER LEARNING RATE, DEPTH AND ROUNDS", *surface_lines(curve),
              "", *neighbourhood_lines(curve, sel),
              "", *fold_count_lines(X, y, train, curve, sel),
              "", "=" * 100, "3. TEST SET (232 postings), selected setting refitted on the 927 training rows",
              *ra.result_lines(GB, res), "", *importance_lines(model),
              "", "=" * 100, "4. GRADIENT BOOSTING AGAINST ADABOOST (same features, same split, same test rows)",
              ("AdaBoost refitted through role_adaboost.fit_tabular with its saved CV curve (role_adaboost.py saves no "
               f"per-posting predictions): learning_rate {ada_fit['rate']:g}, {ada_fit['rounds']} stumps; test accuracy "
               f"{ada['accuracy']:.4f}, matching the published {ADABOOST_PUBLISHED}"),
              *ra.comparison_lines({GB: res, ADA: ada, "tree 1": ada_fit["tree1"]}, y_test),
              "", "AdaBoost's feature importance, for comparison:", *ra.importance_lines(ada_fit["model"]),
              "", "=" * 100, "5. CHECKS"]
    for name, lines in checks.items():
        report += [name, *[f"  {line}" for line in lines]]
    REPORT_PATH.write_text("\n".join(report) + "\n")

    save(plot_cv_curve(curve, sel, ("AdaBoost CV", float(ada_fit["picked"]))), "gb_cv_curve")
    save(plot_confusion(res, sel, ada), "gb_confusion")
    save(plot_vs_adaboost(res, ada, y_test), "gb_vs_adaboost")
    plt.close("all")

    print("\n".join(report))
    for name, lines in checks.items():
        print(f"\ncheck {name}:", *lines, sep="\n  ")
    print(f"\nsaved {REPORT_PATH.relative_to(nb.tc.ROOT)}, {CURVE_PATH.relative_to(nb.tc.ROOT)} and figures/gb_cv_curve.png, "
          "gb_confusion.png, gb_vs_adaboost.png (with thumbnails)")


if __name__ == "__main__":
    main()
