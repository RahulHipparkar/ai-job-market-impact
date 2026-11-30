"""XGBoost on the Module 3 role-family task, tuned with early stopping on a validation slice of the training rows.

Same three classes, the same 1,159 postings and 927/232 split (text_nb.split_rows), and exactly the data gradient
boosting, AdaBoost and tree 1 saw: tree 1's nine features from role_dt.tabular_frame, encoded and median-imputed by
role_dt.tabular_encoder (222 columns when fitted on the 927 training rows). title, seniority and is_near_dup are never
used.

Three-way split. A validation slice is carved from the 927 TRAINING rows, stratified by role family (20%, the same
SPLIT_SEED as the test split): 741 rows to fit on and 186 to validate on. The 232 test rows are never seen during
tuning. For every combination of max_depth, learning_rate, reg_lambda and gamma, the encoder is fitted on the 741 rows and
XGBoost's own early stopping watches the multi-class log loss on the 186 validation rows, stopping once it has not
improved for PATIENCE rounds; the round with the lowest validation log loss is the stopping round. Each combination
is also grown to MAX_ROUNDS without stopping, so its whole validation curve is recorded.

Selection: the highest validation accuracy at the stopping round; ties go to the lower validation log loss there,
then fewer rounds, shallower trees, the smaller learning rate, the smaller reg_lambda and the smaller gamma. The
selected setting is then
REFITTED ON ALL 927 TRAINING ROWS at its stopping round count, with no early stopping, and scored once on the 232 test
rows, so the test comparison with gradient boosting, AdaBoost and tree 1 uses the same training data.

The report also holds the comparison table of every supervised model on the site on the same 232 test rows, each
refitted through its own module and checked against its published accuracy, plus a multinomial logistic regression
on the masked description text (C by 5-fold CV accuracy on the training rows), the three-class counterpart of the
binary logistic regression on the Regression page.

Output: results/xgb_report.txt; results/xgb_cv_curve.csv with the validation and fit-part accuracy and log loss after
every round for every combination; figures/xgb_val_curve.png, xgb_confusion.png, xgb_importance.png and xgb_vs_gb.png,
each with a thumbnail in figures/thumbs/.

usage: python src/role_xgb.py
"""
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from scipy.stats import binomtest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

try:
    from src import regression_models as rm
    from src import role_adaboost as ra
    from src import role_dt as dt
    from src import role_gbm as gbm
    from src import text_nb as nb
    from src.plotstyle import PALETTE, apply_style, save
except ImportError:
    import regression_models as rm
    import role_adaboost as ra
    import role_dt as dt
    import role_gbm as gbm
    import text_nb as nb
    from plotstyle import PALETTE, apply_style, save

REPORT_PATH = nb.tc.ROOT / "results" / "xgb_report.txt"
CURVE_PATH = nb.tc.ROOT / "results" / "xgb_cv_curve.csv"
CLASSES, SHORT, SEED = ra.CLASSES, ra.SHORT, ra.SEED
DEPTHS = [1, 2, 3, 6]  # stumps as in AdaBoost, gradient boosting's range, and XGBoost's default depth
RATES = gbm.RATES  # gradient boosting's learning rates
LAMBDAS = [0.0, 1.0, 10.0]  # the L2 penalty on leaf weights: none, XGBoost's default, strong
GAMMAS = [0.0, 0.5, 2.0]  # min_split_loss: the loss reduction a split must reach to be kept; 0 is XGBoost's default
MAX_ROUNDS = gbm.MAX_ROUNDS
PATIENCE = 50  # early stopping: rounds without a lower validation log loss before training stops
VAL_SIZE = 0.2  # share of the 927 training rows held out for early stopping
N_JOBS = 1  # single-threaded: identical results to multi-threaded here, and the timing is easy to read
EXPECTED_COLUMNS = gbm.EXPECTED_COLUMNS
TOP_N = 15
KEYS = ["max_depth", "learning_rate", "reg_lambda", "gamma"]  # the grid's settings, in sort order
XGB, GB, ADA = "XGBoost", "gradient boosting", "AdaBoost"
COLORS = {GB: PALETTE[2], XGB: PALETTE[1]}  # gradient boosting keeps its colour from its own figures
MUTED, TEXT_COLOR = ra.MUTED, ra.TEXT_COLOR
IMPORTANCE_TYPES = ["total_gain", "weight", "gain", "total_cover", "cover"]
BEYOND_C = [300.0, 1000.0, 3000.0, 10000.0]  # checked, not used, when C lands on the top of the Regression page's grid

# Published test accuracy of every refitted model (the site and each module's report)
PUBLISHED = {"MultinomialNB (masked)": 0.9138, "BernoulliNB (masked)": 0.9353,  # nb_report.txt, adaboost_report.txt
             "tree 1": 0.9224, "tree 4": 0.8879,  # results/dt_report.txt
             "AdaBoost (tabular)": 0.8664, "AdaBoost (text)": 0.9224,  # results/adaboost_report.txt
             "gradient boosting": 0.9224}  # results/gbm_report.txt
# The site's other three-class models: the Naive Bayes page's raw and boilerplate-removed text versions at the alpha its
# cross-validation chose, and the Decision Trees page's other six trees at their cross-validated depths (published test
# accuracy: results/nb_report.txt and results/dt_report.txt)
NB_OTHER = {"MultinomialNB (raw)": ("raw", MultinomialNB, False, 0.01, 0.8362),
            "BernoulliNB (raw)": ("raw", BernoulliNB, True, 0.01, 0.7371),
            "MultinomialNB (boilerplate removed)": ("stripped", MultinomialNB, False, 0.1, 0.9181),
            "BernoulliNB (boilerplate removed)": ("stripped", BernoulliNB, True, 0.5, 0.9353)}
TREES_OTHER = {"tree 1 (entropy)": ("tree1", "entropy", 20, 0.8879), "tree 2": ("tree2", "gini", 12, 0.7672),
               "tree 2 (entropy)": ("tree2", "entropy", 12, 0.7543), "tree 3": ("tree3", "gini", 12, 0.7543),
               "tree 3 (entropy)": ("tree3", "entropy", 20, 0.7155), "tree 4 (entropy)": ("tree4", "entropy", 6, 0.8793)}
PUBLISHED |= {name: spec[-1] for name, spec in (NB_OTHER | TREES_OTHER).items()}
TABLE_ROWS = [("MultinomialNB (raw)", "raw text"), ("BernoulliNB (raw)", "raw text"),
              ("MultinomialNB (boilerplate removed)", "boilerplate removed"),
              ("BernoulliNB (boilerplate removed)", "boilerplate removed"),
              ("MultinomialNB (masked)", "masked text"), ("BernoulliNB (masked)", "masked text"),
              ("tree 1", "tabular"), ("tree 1 (entropy)", "tabular"), ("tree 2", "tabular, no department"),
              ("tree 2 (entropy)", "tabular, no department"), ("tree 3", "tabular, no department or company"),
              ("tree 3 (entropy)", "tabular, no department or company"), ("tree 4", "masked text"),
              ("tree 4 (entropy)", "masked text"), ("multinomial logistic", "masked text"),
              ("AdaBoost (tabular)", "tabular"), ("AdaBoost (text)", "masked text"), ("gradient boosting", "tabular"),
              ("XGBoost", "tabular")]


# ---------------------------------------------------------------- models

def booster(n_estimators: int, max_depth: int, learning_rate: float, reg_lambda: float, gamma: float = 0.0,
            early_stopping_rounds: int | None = None) -> XGBClassifier:
    """XGBoost with everything but the tuned settings left at its defaults (min_child_weight 1, no row or column
    sampling). The last eval metric, the log loss, is the one early stopping watches."""
    return XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                         reg_lambda=reg_lambda, gamma=gamma, objective="multi:softprob", eval_metric=["merror", "mlogloss"],
                         tree_method="hist", early_stopping_rounds=early_stopping_rounds, random_state=SEED,
                         n_jobs=N_JOBS)


def dense(X) -> np.ndarray:
    """The encoder's output as a dense array. XGBoost reads the unstored entries of a sparse matrix as missing, not
    as zero; dense, a 0 in a one-hot or indicator column is a 0, as it is for tree 1, AdaBoost and gradient boosting."""
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def codes(y: pd.Series) -> np.ndarray:
    """Role families as 0, 1, 2 in CLASSES order: XGBoost needs integer classes."""
    return y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()


class XGBRoles(ClassifierMixin, BaseEstimator):
    """XGBClassifier on the role-family labels, mapped to 0, 1, 2 on the way in and back on the way out, so the model
    sits in a pipeline and is scored by role_adaboost.evaluate like every other model."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 3, learning_rate: float = 0.1, reg_lambda: float = 1.0,
                 gamma: float = 0.0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = np.array(CLASSES)
        self.model_ = booster(self.n_estimators, self.max_depth, self.learning_rate, self.reg_lambda, self.gamma).fit(
            dense(X), codes(pd.Series(y)))
        return self

    def predict(self, X):
        return self.classes_[self.model_.predict(dense(X))]

    def predict_proba(self, X):
        return self.model_.predict_proba(dense(X))


def xgb_model(n_estimators: int, max_depth: int, learning_rate: float, reg_lambda: float, gamma: float) -> Pipeline:
    """role_dt's tree-1 encoder, as for AdaBoost and gradient boosting, followed by XGBoost."""
    return Pipeline([("features", dt.tabular_encoder(dt.TREES["tree1"][1])),
                     ("xgb", XGBRoles(n_estimators, max_depth, learning_rate, reg_lambda, gamma))])


def validation_split(y: pd.Series, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 927 training rows split, stratified by role family, into the rows to fit on and the validation slice."""
    return train_test_split(train, test_size=VAL_SIZE, stratify=y.iloc[train], random_state=nb.SPLIT_SEED)


def grid(X: pd.DataFrame, y: pd.Series, fit_pos: np.ndarray, val_pos: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """For every combination: the whole validation curve (grown to MAX_ROUNDS) and XGBoost's early-stopping round."""
    enc = dt.tabular_encoder(dt.TREES["tree1"][1]).fit(X.iloc[fit_pos])
    Xf, Xv = dense(enc.transform(X.iloc[fit_pos])), dense(enc.transform(X.iloc[val_pos]))
    yf, yv = codes(y.iloc[fit_pos]), codes(y.iloc[val_pos])
    evals = [(Xf, yf), (Xv, yv)]  # validation_0: the fit part; validation_1: the validation slice
    frames, stops = [], []
    rounds = np.arange(1, MAX_ROUNDS + 1)
    for depth in DEPTHS:
        for rate in RATES:
            for lam in LAMBDAS:
                for gam in GAMMAS:
                    full = booster(MAX_ROUNDS, depth, rate, lam, gam).fit(Xf, yf, eval_set=evals,
                                                                          verbose=False).evals_result()
                    es = booster(MAX_ROUNDS, depth, rate, lam, gam, PATIENCE).fit(Xf, yf, eval_set=evals, verbose=False)
                    seen = es.evals_result()["validation_1"]["mlogloss"]
                    assert np.array_equal(seen, full["validation_1"]["mlogloss"][:len(seen)])  # same trees, same curve
                    best = int(es.best_iteration)
                    assert best == int(np.argmin(seen))
                    val_acc = 1 - np.array(full["validation_1"]["merror"])
                    frames.append(pd.DataFrame({
                        "max_depth": depth, "learning_rate": rate, "reg_lambda": lam, "gamma": gam, "n_estimators": rounds,
                        "n_trees": rounds * len(CLASSES), "val_accuracy": val_acc,
                        "val_logloss": full["validation_1"]["mlogloss"],
                        "fit_accuracy": 1 - np.array(full["validation_0"]["merror"]),
                        "fit_logloss": full["validation_0"]["mlogloss"]}))
                    pred = es.predict(Xv, iteration_range=(0, best + 1))
                    stops.append({"max_depth": depth, "learning_rate": rate, "reg_lambda": lam, "gamma": gam,
                                  "stop_round": best + 1, "rounds_run": len(seen), "val_right": int((pred == yv).sum()),
                                  "val_accuracy": float((pred == yv).mean()), "val_logloss": float(seen[best]),
                                  "fit_accuracy": float(1 - full["validation_0"]["merror"][best]),
                                  "val_peak": float(val_acc.max()), "val_peak_round": int(val_acc.argmax()) + 1})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(stops)


def load_curve() -> pd.DataFrame:
    """The saved validation curves (results/xgb_cv_curve.csv), for a caller that should not repeat the grid."""
    return pd.read_csv(CURVE_PATH)


def load_stops(n_val: int) -> pd.DataFrame:
    """The early-stopping table that grid() returns, read back from section 3 of the saved report.

    It cannot be rebuilt from the saved curves: early stopping compares the validation log loss at full precision,
    and the curve file keeps 6 decimals, so on a flat stretch rounds that still improved look tied there. The report's
    round counts and val_right are exact; val_accuracy is val_right / n_val, as grid() computes it, and the other
    accuracies and the log loss carry the report's 4 decimals.
    """
    lines = REPORT_PATH.read_text().splitlines()
    head = next(i for i, line in enumerate(lines) if line.split()[:len(KEYS)] == KEYS)
    n = len(DEPTHS) * len(RATES) * len(LAMBDAS) * len(GAMMAS)
    stops = pd.read_csv(io.StringIO("\n".join(lines[head:head + n + 1])), sep=r"\s+")
    assert len(stops) == n and not stops.isna().any().any(), "the report's early-stopping table is incomplete"
    stops[["learning_rate", "reg_lambda", "gamma"]] = stops[["learning_rate", "reg_lambda", "gamma"]].astype(float)
    stops["val_accuracy"] = stops["val_right"] / n_val
    return stops


def select(stops: pd.DataFrame) -> pd.Series:
    """Highest validation accuracy at the stopping round; ties to lower validation log loss, then fewer rounds,
    shallower trees, the smaller learning rate, the smaller reg_lambda and the smaller gamma."""
    order = stops.assign(neg_right=-stops["val_right"]).sort_values(
        ["neg_right", "val_logloss", "stop_round", "max_depth", "learning_rate", "reg_lambda", "gamma"])
    return order.iloc[0].drop("neg_right")


# ---------------------------------------------------------------- the other models

def multinomial_logistic(texts: pd.Series, y: pd.Series, train: np.ndarray, test: np.ndarray) -> dict:
    """Multinomial logistic regression on the masked TF-IDF, the three-class counterpart of the Regression page's
    binary model: same vectoriser, same folds, C from rm.C_GRID by 5-fold CV accuracy on the training rows (the score
    every three-class model was tuned on), ties to the smaller C as on the Regression page. No class weights, like
    every other three-class model in the table."""
    pipe = Pipeline([("vec", nb.make_vectorizer()), ("lr", LogisticRegression(max_iter=10000))])
    folds = StratifiedKFold(nb.CV_FOLDS, shuffle=True, random_state=nb.SPLIT_SEED)
    search = GridSearchCV(pipe, {"lr__C": rm.C_GRID}, cv=folds, scoring="accuracy", refit=False)
    search.fit(texts.iloc[train], y.iloc[train])
    res = search.cv_results_
    table = pd.DataFrame({"cv_mean": res["mean_test_score"], "cv_sd": res["std_test_score"]},
                         index=pd.Index(res["param_lr__C"].astype(float), name="C"))
    best_c = float(table.index[np.isclose(table["cv_mean"], table["cv_mean"].max())].min())
    beyond = None
    if best_c == max(rm.C_GRID):  # on the edge of the grid: how CV accuracy goes on past it (not used to select)
        more = GridSearchCV(pipe, {"lr__C": BEYOND_C}, cv=folds, scoring="accuracy", refit=False)
        more.fit(texts.iloc[train], y.iloc[train])
        beyond = pd.Series(more.cv_results_["mean_test_score"], index=pd.Index(BEYOND_C, name="C"), name="cv_mean")
    model = pipe.set_params(lr__C=best_c).fit(texts.iloc[train], y.iloc[train])
    return {"table": table, "C": best_c, "beyond": beyond, "res": ra.evaluate(model, texts, y, train, test)}


def all_models(df, y, train, test, X, xgb_res: dict) -> dict:
    """Every supervised model on the site, refitted through its own module on the same 232 test rows."""
    tab = ra.fit_tabular(df, y, train, test, ra.load_curves()[ra.TABULAR])  # AdaBoost (tabular) and tree 1
    text = ra.fit_text(df, y, train, test, ra.load_curves()[ra.TEXT])  # AdaBoost (text), tree 4, both Naive Bayes
    sel = gbm.select(gbm.load_curve())
    gb_model = gbm.gbm_model(int(sel["n_estimators"]), float(sel["learning_rate"]), int(sel["max_depth"]))
    gb_res = ra.evaluate(gb_model.fit(X.iloc[train], y.iloc[train]), X, y, train, test)
    variants = nb.build_variants(df)
    logit = multinomial_logistic(variants["masked"], y, train, test)
    results = {"MultinomialNB (masked)": text["results"]["MultinomialNB (alpha 0.1)"],
               "BernoulliNB (masked)": text["results"]["BernoulliNB (alpha 0.5)"], "tree 1": tab["tree1"],
               "tree 4": text["results"]["tree 4"], "multinomial logistic": logit["res"], "AdaBoost (tabular)": tab["ada"],
               "AdaBoost (text)": text["ada"], "gradient boosting": gb_res, "XGBoost": xgb_res}
    for name, (variant, cls, binary, alpha, published) in NB_OTHER.items():
        texts = variants[variant]
        model = Pipeline([("features", nb.make_vectorizer(binary)), ("nb", cls(alpha=alpha))])
        res = ra.evaluate(model.fit(texts.iloc[train], y.iloc[train]), texts, y, train, test)
        assert round(res["accuracy"], 4) == published, (name, res["accuracy"])
        results[name] = res
    for name, tree in TREES_OTHER.items():  # module3_tree checks each against its published accuracy
        results[name] = ra.module3_tree(tree, variants["masked"] if tree[0] == "tree4" else X, y, train, test)
    results = {name: results[name] for name, _ in TABLE_ROWS}  # the table's order: by method
    return {"results": results, "logit": logit, "gb_model": gb_model, "ada": tab["ada"], "tree1": tab["tree1"]}


# ---------------------------------------------------------------- importance

def importance(model: Pipeline) -> tuple[pd.DataFrame, pd.DataFrame]:
    """XGBoost's importance types per encoded column, and summed back to the nine input columns.

    weight, total_gain and total_cover add up across splits, so they sum back to an input column directly; gain and
    cover are averages per split, so for an input column they are its total divided by its split count.
    """
    names = dt.feature_names(model)
    bst = model.named_steps["xgb"].model_.get_booster()
    cols = pd.DataFrame({t: pd.Series(bst.get_score(importance_type=t)) for t in IMPORTANCE_TYPES})
    cols.index = [names[int(k[1:])] for k in cols.index]  # f0, f1, ... in encoder order
    cols = cols.reindex(names).fillna(0.0)
    src = cols[["weight", "total_gain", "total_cover"]].groupby([dt.source_feature(c) for c in cols.index]).sum()
    src["gain"] = (src["total_gain"] / src["weight"]).fillna(0.0)
    src["cover"] = (src["total_cover"] / src["weight"]).fillna(0.0)
    return cols, src.sort_values("total_gain", ascending=False)


def importance_lines(model: Pipeline) -> list[str]:
    cols, src = importance(model)
    used = int((cols["weight"] > 0).sum())
    share = lambda s: s / s.sum()
    table = pd.DataFrame({"total gain share": share(src["total_gain"]), "weight share (splits)": share(src["weight"]),
                          "splits": src["weight"].astype(int), "gain (average per split)": src["gain"],
                          "cover (average per split)": src["cover"]})
    top = cols.assign(**{"total gain share": share(cols["total_gain"])}).sort_values("total_gain", ascending=False)
    top_w = cols.assign(**{"weight share": share(cols["weight"])}).sort_values("weight", ascending=False)
    return [("feature importance. Headline type: total_gain, the loss reduction summed over every split on a column "
             "across all trees, scaled to shares; it is the additive form of XGBoost's 'gain' (the average per split, "
             "and the default of XGBClassifier.feature_importances_), so it can be summed back over one-hot columns. "
             "weight counts the splits on a column; cover is the number of rows the splits on it see."),
            f"{used} of {len(cols)} encoded columns are used by at least one split",
            "by input column:", table.to_string(float_format="{:.3f}".format),
            f"top {TOP_N} encoded columns by total gain:",
            top.head(TOP_N)[["total gain share", "weight", "gain"]].to_string(float_format="{:.4f}".format),
            f"top {TOP_N} encoded columns by weight (split count):",
            top_w.head(TOP_N)[["weight share", "weight", "gain"]].to_string(float_format="{:.4f}".format)]


# ---------------------------------------------------------------- report lines

def setup_lines(n_columns: int) -> list[str]:
    return [(f"features: tree 1's nine columns {', '.join(dt.TREES['tree1'][1])}; encoded by role_dt.tabular_encoder; "
             f"{n_columns} columns when fitted on the 927 training rows (the final model)"),
            (f"model: xgboost.XGBClassifier, objective multi:softprob (one tree per class per round, so {len(CLASSES)} "
             f"trees a round), tree_method hist, min_child_weight 1, no row or column sampling, "
             f"random_state {SEED}, n_jobs {N_JOBS}"),
            (f"grid: max_depth {DEPTHS} x learning_rate {RATES} x reg_lambda {LAMBDAS} x gamma {GAMMAS} = "
             f"{len(DEPTHS) * len(RATES) * len(LAMBDAS) * len(GAMMAS)} combinations; each grown to {MAX_ROUNDS:,} rounds for its "
             f"curve, and fitted again with early stopping (patience {PATIENCE} rounds on the validation log loss)")]


def split_lines(df, y, train, test, fit_pos, val_pos) -> list[str]:
    ids = df["jobId"].astype(str).to_numpy()
    parts = {"fit (training rows minus the validation slice)": fit_pos, "validation slice (from the training rows)": val_pos,
             "test": test}
    sets = {k: set(ids[v]) for k, v in parts.items()}
    (_, sa), (_, sb), (_, sc) = sets.items()
    sample = set(pd.read_csv(nb.tc.ROOT / "data" / "samples" / "gb_train_sample.csv", dtype={"jobId": str})["jobId"])
    out = [f"{name}: {len(pos)} rows; " + ", ".join(f"{k} {v}" for k, v in y.iloc[pos].value_counts().reindex(CLASSES).items())
           for name, pos in parts.items()]
    out += [(f"job IDs in more than one set: fit and validation {len(sa & sb)}, fit and test {len(sa & sc)}, "
             f"validation and test {len(sb & sc)}; fit and validation together are the {len(train)} training rows: "
             f"{(sa | sb) == set(ids[train])}"),
            (f"the ten postings of gb_train_sample.csv: {len(sample & sa)} in the fit part, {len(sample & sb)} in the "
             f"validation slice")]
    return out


def stop_table_lines(stops: pd.DataFrame) -> list[str]:
    t = stops.sort_values(KEYS).copy()
    for c in ("learning_rate", "reg_lambda", "gamma"):
        t[c] = t[c].map("{:g}".format)
    cols = ["max_depth", "learning_rate", "reg_lambda", "gamma", "stop_round", "rounds_run", "val_right", "val_accuracy",
            "val_logloss", "fit_accuracy", "val_peak", "val_peak_round"]
    return [("every combination at its early-stopping round (stop_round: the round with the lowest validation log loss; "
             f"rounds_run: where early stopping halted, {PATIENCE} rounds later; val_peak: the best validation accuracy "
             "anywhere on the curve, for comparison):"),
            t[cols].to_string(index=False, formatters={"val_accuracy": "{:.4f}".format, "val_logloss": "{:.4f}".format,
                                                       "fit_accuracy": "{:.4f}".format, "val_peak": "{:.4f}".format}),
            (f"early stopping had not triggered by the {MAX_ROUNDS:,}-round cap (fewer than {PATIENCE} rounds since the "
             "lowest validation log loss), so these stopping rounds are the best within the cap and might have come "
             "later with more rounds: " + (", ".join(f"depth {int(r.max_depth)} rate {r.learning_rate:g} lambda "
                                                     f"{r.reg_lambda:g} gamma {r.gamma:g} ({int(r.stop_round)})"
                                                for r in stops.sort_values(KEYS).itertuples()
                                                if r.rounds_run >= MAX_ROUNDS) or "none"))]


def neighbour_lines(curve: pd.DataFrame, stops: pd.DataFrame, sel: pd.Series) -> list[str]:
    d, r, lam, gam, n = (int(sel["max_depth"]), float(sel["learning_rate"]), float(sel["reg_lambda"]),
                         float(sel["gamma"]), int(sel["stop_round"]))
    n_val = int(sel["val_right"] / sel["val_accuracy"] + 0.5)

    def at(dd, rr, ll, gg):
        row = stops[(stops["max_depth"] == dd) & (stops["learning_rate"] == rr) & (stops["reg_lambda"] == ll)
                    & (stops["gamma"] == gg)].iloc[0]
        return f"{row['val_accuracy']:.4f} at {int(row['stop_round'])} rounds"

    near = lambda seq, v: [seq[k] for k in range(len(seq)) if abs(k - seq.index(v)) <= 1]
    same = curve[(curve["max_depth"] == d) & (curve["learning_rate"] == r) & (curve["reg_lambda"] == lam)
                 & (curve["gamma"] == gam)]
    same = same.set_index("n_estimators")["val_accuracy"]
    window = same.loc[max(1, n - 50):min(MAX_ROUNDS, n + 50)]
    steps = [k for k in (n - 50, n - 25, n - 10, n, n + 10, n + 25, n + 50) if 1 <= k <= MAX_ROUNDS]
    return [(f"selected: max_depth {d}, learning_rate {r:g}, reg_lambda {lam:g}, gamma {gam:g}; early-stopping round {n} "
             f"({n * len(CLASSES)} trees); validation accuracy {sel['val_accuracy']:.4f} ({int(sel['val_right'])} of "
             f"{n_val}), validation log loss {sel['val_logloss']:.4f}; fit-part accuracy {sel['fit_accuracy']:.4f}"),
            "  neighbouring learning rates (same depth, reg_lambda and gamma, each at its own stopping round): "
            + "; ".join(f"{x:g}: {at(d, x, lam, gam)}" for x in near(RATES, r)),
            "  neighbouring depths (same learning rate, reg_lambda and gamma): "
            + "; ".join(f"depth {x}: {at(x, r, lam, gam)}" for x in near(DEPTHS, d)),
            "  neighbouring reg_lambda (same depth, learning rate and gamma): "
            + "; ".join(f"{x:g}: {at(d, r, x, gam)}" for x in near(LAMBDAS, lam)),
            "  neighbouring gamma (same depth, learning rate and reg_lambda): "
            + "; ".join(f"{x:g}: {at(d, r, lam, x)}" for x in near(GAMMAS, gam)),
            "  the selected curve around its stopping round (validation accuracy): "
            + ", ".join(f"{k} {same.loc[k]:.4f}" for k in steps),
            (f"  within 50 rounds either side: validation accuracy ranges {window.min():.4f} to {window.max():.4f}; "
             # 1e-6: above the saved curve's 6-decimal rounding, far below one posting (1 / n_val)
             f"{int((window >= sel['val_accuracy'] - 1 / n_val - 1e-6).sum())} of {len(window)} round counts within one "
             f"validation posting ({1 / n_val:.4f}) of the selected value")]


def logloss_choice_line(stops: pd.DataFrame) -> str:
    alt = stops.sort_values(["val_logloss", "stop_round", *KEYS]).iloc[0]
    return (f"for comparison, selecting on validation log loss alone would pick max_depth {int(alt['max_depth'])}, "
            f"learning_rate {alt['learning_rate']:g}, reg_lambda {alt['reg_lambda']:g}, gamma {alt['gamma']:g} at "
            f"{int(alt['stop_round'])} rounds "
            f"(validation log loss {alt['val_logloss']:.4f}, accuracy {alt['val_accuracy']:.4f}); not used, and not "
            "scored on the test rows")


def effect_lines(stops: pd.DataFrame) -> list[str]:
    """What each regularisation setting does to the validation postings right at the stopping round: the average at
    each value, and at how many of the other settings' combinations a non-zero value beats zero."""
    out = []
    for col, values in (("reg_lambda", LAMBDAS), ("gamma", GAMMAS)):
        others = [k for k in KEYS if k != col]
        by = stops.groupby(col)["val_right"]
        out.append(f"{col}: validation postings right at the stopping round, mean (min to max) over the "
                   f"{len(stops) // len(values)} other combinations: "
                   + "; ".join(f"{v:g}: {by.mean()[v]:.1f} ({by.min()[v]} to {by.max()[v]})" for v in values))
        zero = stops[stops[col] == 0].set_index(others)["val_right"]
        for v in values[1:]:
            other = stops[stops[col] == v].set_index(others)["val_right"]
            beats, ties = int((other > zero).sum()), int((other == zero).sum())
            out.append(f"  {col} {v:g} against 0, same {', '.join(others)}: higher at {beats}, equal at {ties}, lower at "
                       f"{len(zero) - beats - ties} of {len(zero)}"
                       + (" (higher at: " + "; ".join(
                           f"depth {i[0]} rate {i[1]:g} {others[2]} {i[2]:g}: {other[i]} against {zero[i]}"
                           for i in other.index if other[i] > zero[i]) + ")" if beats else ""))
    return out


def beyond_lines(logit: dict) -> list[str]:
    """When C is the top of the grid, whether CV accuracy keeps climbing past it (training rows only)."""
    b = logit["beyond"]
    if b is None:
        return []
    top = float(logit["table"]["cv_mean"].max())
    return [(f"C = {logit['C']:g} is the top of the Regression page's grid, so CV accuracy was also checked past it "
             f"(training rows only; not used to select): " + ", ".join(f"C {c:g} {v:.4f}" for c, v in b.items())
             + f". It stays between {min(top, b.min()):.4f} and {max(top, b.max()):.4f}: a plateau, so the edge choice "
             f"gives up at most {max(0.0, b.max() - top):.4f} of CV accuracy")]


def table_lines(results: dict, y_test: pd.Series) -> list[str]:
    yv = y_test.to_numpy()
    feats = dict(TABLE_ROWS)
    t = pd.DataFrame({name: {"features": feats[name], "test accuracy": r["accuracy"], "macro F1": r["macro_f1"],
                             **{f"recall {SHORT[c]}": r["per_class"].loc[c, "recall"] for c in CLASSES},
                             "correct (of 232)": int((r["pred"] == yv).sum())}
                      for name, r in results.items()}).T
    return [t.to_string(formatters={c: ("{:.4f}".format if c not in ("features", "correct (of 232)") else str)
                                    for c in t.columns})]


def mcnemar(a: dict, b: dict, y_test: pd.Series) -> tuple[int, int, float]:
    yv = y_test.to_numpy()
    ra_, rb_ = a["pred"] == yv, b["pred"] == yv
    only_a, only_b = int((ra_ & ~rb_).sum()), int((~ra_ & rb_).sum())
    return only_a, only_b, (binomtest(min(only_a, only_b), only_a + only_b).pvalue if only_a + only_b else 1.0)


def leader_lines(results: dict, y_test: pd.Series) -> list[str]:
    yv, n = y_test.to_numpy(), len(y_test)
    right = {k: int((r["pred"] == yv).sum()) for k, r in results.items()}
    ranked = sorted(right.items(), key=lambda kv: -kv[1])
    top = ranked[0][1]
    leaders = [k for k, v in ranked if v == top]
    second = max(v for v in right.values() if v < top)
    runners = [k for k, v in ranked if v == second]
    out = [(f"leader on test accuracy: {', '.join(leaders)} ({top} of {n} = {top / n:.4f}); next: {', '.join(runners)} "
            f"({second} of {n} = {second / n:.4f}); margin {top - second} postings = {100 * (top - second) / n:.2f} "
            f"accuracy points (one posting = {100 / n:.2f})")]
    for lead in leaders:
        for run in runners:
            a, b, p = mcnemar(results[lead], results[run], y_test)
            out.append(f"  {lead} vs {run}: {a + b} postings separate them; right only by {lead} {a}, only by {run} {b}; "
                       f"exact McNemar p = {p:.3f}" + ("; not significant at 0.05" if p >= 0.05 else ""))
    out.append("ranking by correct test postings: " + ", ".join(f"{k} {v}" for k, v in ranked))
    return out


def published_lines(results: dict) -> list[str]:
    out = []
    for name, expected in PUBLISHED.items():
        actual = results[name]["accuracy"]
        out.append(f"{name}: published {expected:.4f}, refitted {actual:.4f}, reproduced {round(actual, 4) == expected}")
    return out


# ---------------------------------------------------------------- figures

def rate_colors() -> dict[float, tuple]:
    ramp = LinearSegmentedColormap.from_list("rates", ["#B9B8E4", PALETTE[0], "#1E1D52"])
    return {r: ramp(i / (len(RATES) - 1)) for i, r in enumerate(RATES)}


def plot_val_curve(curve: pd.DataFrame, stops: pd.DataFrame, sel: pd.Series, n_val: int, points: int = 90):
    """Validation accuracy against rounds at the selected reg_lambda and gamma: one panel per depth, one line per
    learning rate, a dot at each curve's early-stopping round."""
    colors = rate_colors()
    d_sel, r_sel, lam, gam, n_sel = (int(sel["max_depth"]), float(sel["learning_rate"]), float(sel["reg_lambda"]),
                                     float(sel["gamma"]), int(sel["stop_round"]))
    stops = stops[(stops["reg_lambda"] == lam) & (stops["gamma"] == gam)]
    curve = curve[(curve["reg_lambda"] == lam) & (curve["gamma"] == gam)]
    fig, axes = plt.subplots(1, len(DEPTHS), figsize=(11, 5.6), sharey=True)
    for ax, d in zip(axes, DEPTHS):
        for r in RATES:
            stop = stops[(stops["max_depth"] == d) & (stops["learning_rate"] == r)].iloc[0]
            keep = set(np.unique(np.geomspace(1, MAX_ROUNDS, points).round().astype(int))) | {int(stop["stop_round"])}
            c = curve[(curve["max_depth"] == d) & (curve["learning_rate"] == r) & curve["n_estimators"].isin(keep)]
            ax.plot(c["n_estimators"], c["val_accuracy"], color=colors[r], lw=2.4 if (d, r) == (d_sel, r_sel) else 1.4)
            at = c[c["n_estimators"] == int(stop["stop_round"])]
            ax.scatter(at["n_estimators"], at["val_accuracy"], s=26, color=colors[r], edgecolor="white", lw=0.8, zorder=4)
            if (d, r) == (d_sel, r_sel):
                ax.plot(c["n_estimators"], c["fit_accuracy"], color=colors[r], lw=1.4, ls="--")
                ax.scatter([n_sel], [sel["val_accuracy"]], s=170, marker="*", color=TEXT_COLOR, zorder=5)
                ax.annotate(f"selected: rate {r_sel:g},\ndepth {d_sel}, stops at {n_sel}\nrounds, validation "
                            f"{sel['val_accuracy']:.3f}", xy=(n_sel, sel["val_accuracy"]), xytext=(1.15, 0.99), va="top",
                            fontsize=9, color=TEXT_COLOR, arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1})
        ax.set_xscale("log")
        ax.set_xlim(1, MAX_ROUNDS)
        ax.set_xlabel("Boosting rounds, log scale")
        ax.set_title(f"max_depth {d}", fontsize=11)
    axes[0].set_ylabel(f"Accuracy on the {n_val} validation postings")
    handles = [plt.Line2D([], [], color=colors[r], lw=2.2, label=f"{r:g}") for r in RATES]
    handles += [plt.Line2D([], [], color=MUTED, lw=1.4, label="solid: validation"),
                plt.Line2D([], [], color=MUTED, lw=1.4, ls="--", label="dashed: fit part (selected)"),
                plt.Line2D([], [], marker="o", ls="", color=MUTED, ms=5, label="early-stopping round"),
                plt.Line2D([], [], marker="*", ls="", color=TEXT_COLOR, ms=12, label="selected")]
    fig.legend(handles=handles, title="learning rate", loc="lower center", ncols=len(handles), frameon=False,
               fontsize=8.6, title_fontsize=9.5, bbox_to_anchor=(0.5, -0.01), columnspacing=0.9, handlelength=1.7)
    fig.suptitle(f"XGBoost: validation accuracy as rounds are added ({n_val} validation postings, reg_lambda {lam:g}, "
                 f"gamma {gam:g})")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def plot_confusion(res: dict, sel: pd.Series, gb: dict):
    notes = [f"max_depth {int(sel['max_depth'])}, learning rate {float(sel['learning_rate']):g},",
             f"reg_lambda {float(sel['reg_lambda']):g}, gamma {float(sel['gamma']):g}, {int(sel['stop_round'])} rounds",
             f"accuracy {res['accuracy']:.1%}, macro F1 {res['macro_f1']:.3f}",
             f"train accuracy {res['train_accuracy']:.1%}",
             f"(gradient boosting: accuracy {gb['accuracy']:.1%}, macro F1 {gb['macro_f1']:.3f})",
             "FD forward_deployed, Sol solutions, SWE software_eng"]
    return ra.plot_confusion(res, f"XGBoost (tree 1's tabular features): test set (n = "
                                  f"{int(res['confusion'].to_numpy().sum())})", notes)


def plot_importance(model: Pipeline):
    """Total gain against split count (weight), by input column, and the top encoded columns by total gain."""
    cols, src = importance(model)
    gain = src["total_gain"] / src["total_gain"].sum()
    weight = src["weight"] / src["weight"].sum()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.4]})
    y, h = np.arange(len(src))[::-1], 0.38
    a1.barh(y + h / 2, gain.values, h, color=PALETTE[1], label="total gain", zorder=3)
    a1.barh(y - h / 2, weight.values, h, color=PALETTE[0], label="weight (split count)", zorder=3)
    for yy, g, w in zip(y, gain.values, weight.values):
        a1.text(g + 0.008, yy + h / 2, f"{g:.3f}", va="center", fontsize=8.5, color=TEXT_COLOR)
        a1.text(w + 0.008, yy - h / 2, f"{w:.3f}", va="center", fontsize=8.5, color=TEXT_COLOR)
    a1.set_yticks(y, src.index)
    a1.set_xlim(0, max(gain.max(), weight.max()) * 1.18)
    a1.set_xlabel("Share of the model's total")
    a1.set_title("By input column: total gain against split count", fontsize=11)
    a1.legend(frameon=False, loc="lower right")
    a1.grid(axis="y", visible=False)

    top = (cols["total_gain"] / cols["total_gain"].sum()).sort_values(ascending=False).head(TOP_N)[::-1]
    a2.barh(np.arange(len(top)), top.values, color=PALETTE[1], zorder=3)
    for k, v in enumerate(top.values):
        a2.text(v + 0.004, k, f"{v:.3f}", va="center", fontsize=8.5, color=TEXT_COLOR)
    a2.set_yticks(np.arange(len(top)), [t if len(t) <= 48 else t[:46] + "…" for t in top.index], fontsize=8.8)
    a2.set_xlim(0, top.max() * 1.2)
    a2.set_xlabel("Share of total gain")
    a2.set_title(f"Top {TOP_N} encoded columns by total gain", fontsize=11)
    a2.grid(axis="y", visible=False)
    fig.suptitle("XGBoost feature importance (total gain, and split count for comparison)")
    fig.tight_layout()
    return fig


def plot_vs_gb(xgb: dict, gb: dict, y_test: pd.Series):
    """XGBoost against gradient boosting: accuracy and recall per class, and the postings only one gets right."""
    names, res = [GB, XGB], {GB: gb, XGB: xgb}
    metrics = ["accuracy", *[f"recall {SHORT[c]}" for c in CLASSES]]
    values = {n: [r["accuracy"], *[r["per_class"].loc[c, "recall"] for c in CLASSES]] for n, r in res.items()}
    yv = y_test.to_numpy()
    right = {n: r["pred"] == yv for n, r in res.items()}
    only = {n: [int((right[n] & ~right[o] & (yv == c)).sum()) for c in CLASSES] for n, o in [(GB, XGB), (XGB, GB)]}
    a, b = sum(only[XGB]), sum(only[GB])
    p = binomtest(min(a, b), a + b).pvalue if a + b else 1.0

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1.35, 1]})
    x, w = np.arange(len(metrics)), 0.36
    for j, n in enumerate(names):
        bars = a1.bar(x + (j - 0.5) * w, values[n], w, color=COLORS[n], label=n, zorder=3)
        for bar, v in zip(bars, values[n]):
            a1.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9, color=TEXT_COLOR)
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
            a2.text(bar.get_x() + bar.get_width() / 2, v + 0.15, str(v), ha="center", fontsize=10, color=TEXT_COLOR)
    a2.set_xticks(x2, [SHORT[c] for c in CLASSES])
    a2.yaxis.set_major_locator(MaxNLocator(integer=True))
    a2.set_ylim(0, max(max(v) for v in only.values()) * 1.3 + 1)
    a2.set_ylabel("Test postings")
    a2.set_title(f"Postings only one model gets right: XGBoost {a}, gradient boosting {b}\n"
                 f"net {a - b:+d} postings ({100 * (a - b) / len(yv):+.1f} points), exact McNemar p = {p:.3f}",
                 fontsize=11)
    a2.legend(frameon=False, loc="upper right")
    a2.grid(axis="x", visible=False)
    fig.suptitle(f"XGBoost against gradient boosting: same tabular features, same {len(yv)} test postings")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- main

def main() -> None:
    apply_style()
    df, _ = nb.load_subset()
    y = df["role_family"]
    train, test = nb.split_rows(y)
    X = dt.tabular_frame(df)
    y_test = y.iloc[test]
    fit_pos, val_pos = validation_split(y, train)

    curve, stops = grid(X, y, fit_pos, val_pos)
    curve.to_csv(CURVE_PATH, index=False, float_format="%.6f")
    sel = select(stops)
    depth, rate, lam, gam, rounds = (int(sel["max_depth"]), float(sel["learning_rate"]), float(sel["reg_lambda"]),
                                     float(sel["gamma"]), int(sel["stop_round"]))
    model = xgb_model(rounds, depth, rate, lam, gam).fit(X.iloc[train], y.iloc[train])
    res = ra.evaluate(model, X, y, train, test)
    n_columns = len(dt.feature_names(model))

    every = all_models(df, y, train, test, X, res)
    results, gb_res = every["results"], every["results"][GB]
    n_gb_columns = len(dt.feature_names(every["gb_model"]))

    checks = {"a. three-way split": split_lines(df, y, train, test, fit_pos, val_pos),
              "b. encoded columns": [(f"XGBoost {n_columns}; gradient boosting {n_gb_columns}; expected "
                                      f"{EXPECTED_COLUMNS}; all equal: {n_columns == n_gb_columns == EXPECTED_COLUMNS}")],
              "d. confusion matrix": gbm.confusion_check_lines(res, y_test),
              "e. refitted models against their published test accuracy": published_lines(results),
              "f. selection neighbourhood": neighbour_lines(curve, stops, sel)}

    logit = every["logit"]
    report = ["XGBOOST: role family (forward_deployed / solutions / software_eng)",
              ("Module 3 subset (1,159 postings), Module 3 split (927 training, 232 test); tuned on the training rows "
               "only, scored once on the test rows. Never used as features: "
               + ", ".join(c for c in dt.EXCLUDED if c != "role_family") + "."),
              "", "=" * 100, "1. SETUP", *setup_lines(n_columns),
              "", "=" * 100, "2. THREE-WAY SPLIT: a validation slice carved from the 927 training rows, stratified",
              *split_lines(df, y, train, test, fit_pos, val_pos),
              "", "=" * 100, "3. EARLY STOPPING ON THE VALIDATION SLICE, OVER MAX_DEPTH, LEARNING RATE, REG_LAMBDA AND GAMMA",
              *stop_table_lines(stops), "", *effect_lines(stops), "",
              ("selection: the highest validation accuracy at the early-stopping round; ties go to the lower validation "
               "log loss there, then fewer rounds, shallower trees, the smaller learning rate, the smaller "
               "reg_lambda and the smaller gamma"),
              *neighbour_lines(curve, stops, sel), logloss_choice_line(stops), "",
              (f"FINAL MODEL: the selected setting (max_depth {depth}, learning_rate {rate:g}, reg_lambda {lam:g}, "
               f"gamma {gam:g}) was "
               f"refitted on ALL 927 training rows (the {len(fit_pos)} fit rows and the {len(val_pos)} validation rows "
               f"together) for exactly {rounds} rounds, the round count early stopping found, with no early stopping in "
               "the refit; the encoder and medians were refitted on the 927 rows too. That model was scored once on the "
               "232 test rows, so it trains on the same 927 postings as gradient boosting, AdaBoost and tree 1."),
              "", "=" * 100, "4. TEST SET (232 postings)", *ra.result_lines(XGB, res), "", *importance_lines(model),
              "", "=" * 100, "5. XGBOOST AGAINST GRADIENT BOOSTING, ADABOOST AND TREE 1 (same features, split and test rows)",
              *ra.comparison_lines({XGB: res, GB: gb_res, ADA: every["ada"], "tree 1": every["tree1"]}, y_test),
              "", "=" * 100, "6. EVERY SUPERVISED MODEL ON THE SITE, SAME 232 TEST POSTINGS, ALL THREE-CLASS",
              ("each model refitted through its own module (role_adaboost.fit_tabular for AdaBoost (tabular) and tree 1; "
               "role_adaboost.fit_text for AdaBoost (text), tree 4 and the two masked-text Naive Bayes models; "
               "role_adaboost.module3_tree for the Decision Trees page's other six trees; text_nb's vectoriser at the "
               "published alpha for the Naive Bayes page's raw and boilerplate-removed versions; role_gbm for gradient "
               "boosting) and checked against its published accuracy (check e). The Regression page's logistic "
               "regression answers a binary question (forward_deployed against the rest), so a multinomial logistic "
               "regression on the same masked text answers the three-class one here."),
              (f"multinomial logistic regression: masked TF-IDF (text_nb.make_vectorizer), lbfgs, no class weights; C by "
               f"stratified {nb.CV_FOLDS}-fold CV accuracy on the training rows over {rm.C_GRID}, ties to the smaller C:"),
              logit["table"].to_string(float_format="{:.4f}".format), f"selected C = {logit['C']:g}",
              *beyond_lines(logit), "",
              *table_lines(results, y_test), "", *leader_lines(results, y_test),
              "", "=" * 100, "7. CHECKS"]
    for name, lines in checks.items():
        report += [name, *[f"  {line}" for line in lines]]
    REPORT_PATH.write_text("\n".join(report) + "\n")

    save(plot_val_curve(curve, stops, sel, len(val_pos)), "xgb_val_curve")
    save(plot_confusion(res, sel, gb_res), "xgb_confusion")
    save(plot_importance(model), "xgb_importance")
    save(plot_vs_gb(res, gb_res, y_test), "xgb_vs_gb")
    plt.close("all")

    print("\n".join(report))
    print(f"\nsaved {REPORT_PATH.relative_to(nb.tc.ROOT)}, {CURVE_PATH.relative_to(nb.tc.ROOT)} and figures/xgb_val_curve.png, "
          "xgb_confusion.png, xgb_importance.png, xgb_vs_gb.png (with thumbnails)")


if __name__ == "__main__":
    main()
