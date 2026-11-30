"""Write samples of the data fed to the Module 5 models, gradient boosting and XGBoost, and draw them as PNG tables.

Both models see exactly the data AdaBoost saw (role_gbm.py, role_xgb.py), so these are the AdaBoost samples of
make_module4_samples.adaboost_tables, drawn again under each model's own names and titles: the same ten postings in
the same order, encoded by the same tree-1 encoder fitted on the 927 training rows. The input table shows the one-hot
encoding step, two categorical columns beside the 0/1 columns they become; the train and test tables show rows as the
trees receive them, after encoding and median imputation. XGBoost's final model is refitted on all 927 training rows
(its validation slice is carved from them only to find the stopping round), so its training sample is the same.

The PNG tables show each jobId cut as the AdaBoost tables cut it; the CSVs keep the full identifier. Train and test
samples never share a jobId.

Output: data/samples/gb_input_sample.csv, gb_train_sample.csv, gb_test_sample.csv and the xgb_ samples of the same
names, and the matching PNG tables in figures/samples/.

usage: python src/make_module5_samples.py
"""

import pandas as pd

import make_module3_samples as m3
import make_module4_samples as m4s
import text_nb as nb
from make_sample_images import SAMPLES_DIR, render, truncate
from plotstyle import apply_style

AB_NAMES = ["ab_input_sample", "ab_train_sample", "ab_test_sample"]
OLD_MODEL = "AdaBoost"  # the model named at the start of each AdaBoost table title
MODELS = {"gb": "Gradient boosting", "xgb": "XGBoost"}  # file prefix: the model named at the start of each title


def module5_tables(subset: pd.DataFrame) -> tuple[dict[str, tuple[pd.DataFrame, str]], int]:
    """The AdaBoost sample tables under the gradient boosting and XGBoost names and titles."""
    tables, n_columns = m4s.adaboost_tables(subset)
    out = {}
    for prefix, model in MODELS.items():
        for ab_name in AB_NAMES:
            table, title = tables[ab_name]
            assert title.startswith(OLD_MODEL), title
            out[ab_name.replace("ab_", f"{prefix}_", 1)] = (table, model + title[len(OLD_MODEL):])
    return out, n_columns


def same_postings(old: str, new: str) -> str:
    a = pd.read_csv(SAMPLES_DIR / f"{old}.csv", dtype={"jobId": str})["jobId"].tolist()
    b = pd.read_csv(SAMPLES_DIR / f"{new}.csv", dtype={"jobId": str})["jobId"].tolist()
    same_file = (SAMPLES_DIR / f"{old}.csv").read_bytes() == (SAMPLES_DIR / f"{new}.csv").read_bytes()
    return f"   {new}.csv against {old}.csv: {len(b)} rows, jobIds equal in order {a == b}; CSV byte-identical {same_file}"


def main() -> None:
    apply_style()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    subset, _ = nb.load_subset()
    tables, n_columns = module5_tables(subset)
    print(f"tree-1 encoder: {n_columns} columns after one-hot encoding (fitted on the training rows only)")
    for prefix in MODELS:
        train_ids = set(tables[f"{prefix}_train_sample"][0]["jobId"])
        test_ids = set(tables[f"{prefix}_test_sample"][0]["jobId"])
        assert not train_ids & test_ids, "train and test samples share a jobId"
        print(f"{prefix}: train and test samples share a jobId: {bool(train_ids & test_ids)}")
    n = m3.id_chars(pd.concat([t["jobId"] for t, _ in tables.values()]))
    print(f"jobId shown to {n} characters")
    for name, (table, title) in tables.items():
        table.to_csv(SAMPLES_DIR / f"{name}.csv", index=False)
        shown = m4s.adaboost_formatted(table)
        shown["jobId"] = [truncate(v, n + 1) for v in shown["jobId"]]
        print("saved", render(shown, name, title, list(shown.columns), max_rows=m3.N_ROWS,
                              max_cols=len(shown.columns)))

    print("check c. the same ten postings, in the same order, as the AdaBoost samples:")
    for ab_name in AB_NAMES:
        print(same_postings(ab_name, ab_name.replace("ab_", "gb_", 1)))
    print("check c. the XGBoost samples against the gradient boosting samples:")
    for ab_name in AB_NAMES:
        print(same_postings(ab_name.replace("ab_", "gb_", 1), ab_name.replace("ab_", "xgb_", 1)))


if __name__ == "__main__":
    main()
