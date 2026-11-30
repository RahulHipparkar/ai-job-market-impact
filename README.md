# AI job market impact

Separating AI from interest rates and the post-pandemic correction as explanations for the fall in tech job postings, 2019 to 2026.

## The question

From their peak in March 2022 to August 2026, job postings in AI-exposed sectors fell by roughly 67 percent, while postings in control sectors fell by roughly 36 percent and recovered above their pre-pandemic level. This project asks how much of that gap AI explains, and how much belongs to higher interest rates and the correction of pandemic-era overhiring. It works from five data sources covering 2019 to 2026.

## Live site

https://rahulhipparkar.github.io/ai-job-market-impact/

## Status

- Data preparation and exploratory analysis — complete
- Clustering (k-means and hierarchical) and PCA — complete
- Naive Bayes (multinomial and Bernoulli) and decision trees — complete
- Regression (linear and logistic) and AdaBoost — complete
- Gradient boosting, XGBoost and the conclusions — complete

## Data sources

| Source | Type | What it gives | Records | Dates covered |
|---|---|---|---|---|
| Hacker News | API | Monthly "Who is hiring?" posts | 48,296 postings | 2019-01-02 to 2026-09-07 |
| ATS job boards (Apify) | API | Postings from 19 companies on Greenhouse, Lever and Ashby | 4,294 postings | 2009-12-05 to 2026-09-08 |
| Indeed Hiring Lab | Download | Posting indexes by sector, metro and state, and the AI share of postings | 1,801,661 rows | 2019-01-01 to 2026-08-28 |
| BLS Public Data API | API | JOLTS, CES and OEWS series | 1,956 rows across 22 series | 2015-01-01 to 2026-08-01 |
| OEWS annual files | Download | Employment and wages by occupation | 33 trend rows from 7 workbooks | 2019 to 2025 |

## Pipeline

- Hacker News: 52,040 raw comments to 48,296 cleaned postings, dropping 3,744 dead or deleted.
- ATS job boards: 4,409 raw rows from four exports to 4,294 postings, dropping 115 duplicate job IDs.
- Indeed Hiring Lab: five already tidy files reshaped to 1,801,661 rows, no rows dropped.
- BLS API: 22 series to 1,956 rows (JOLTS 1,668, CES 280, OEWS 8).
- OEWS annual files: 9,670 rows read from seven workbooks to 33 trend rows for six occupations.

Issues are flagged in columns rather than dropped. Each cleaning script writes a report next to its output in `data/processed/`.

## Repository layout

```
data/       raw, interim and processed tables, the pay ranges read from posting text (module4/),
            plus small committed samples
src/        fetch and clean scripts, clustering, PCA, Naive Bayes, decision tree, regression and AdaBoost
            modules, gradient boosting (role_gbm.py) and XGBoost (role_xgb.py), the pay-range extraction,
            figure and sample scripts (among them make_module5_samples.py, make_module5_concept_figures.py
            and make_conclusions_figures.py), and the shared plot style
notebooks/  01_data_prep_eda.ipynb, the exploratory pass, 02_clustering_pca.ipynb, clustering and PCA,
            03_naive_bayes_dt.ipynb, Naive Bayes and decision trees, 04_regression_adaboost.ipynb,
            regression and AdaBoost, and 05_gradient_boosting_xgboost.ipynb, gradient boosting and XGBoost
figures/    charts and thumbnails used by the site
site/       Quarto source for the website
docs/       rendered site, served by GitHub Pages
results/    text reports and result tables written by the analysis notebooks and scripts
```

## Running it

Install the environment (Python 3.12):

```
uv sync
```

Create a `.env` file in the repository root with two variables:

- `APIFY_TOKEN` — created in an Apify account. How it is sent is documented at https://docs.apify.com/api/v2
- `BLS_API_KEY` — free registration at https://www.bls.gov/developers/

Fetch the raw data. `fetch_apify.py` calls a paid actor and costs money on every run, billed per job scraped, so check the group and caps before running it.

```
python src/fetch_hn.py --start-month 2019-01
python src/fetch_bls.py --survey all
python src/fetch_apify.py --group A --max-items 4000 --max-per-company 1000
python src/fetch_apify.py --group B --max-items 1200 --max-per-company 120
```

Two sources have no fetch script. Clone https://github.com/hiring-lab/job_postings_tracker and https://github.com/hiring-lab/ai-tracker into `data/raw/indeed/`, and download the national OEWS workbook for each year from https://www.bls.gov/oes/tables.htm into `data/raw/bls/oews/`.

Then clean, in this order, because the stage 2 scripts read the stage 1 output:

```
python src/clean_hn.py
python src/clean_hn_stage2.py
python src/clean_ats.py
python src/clean_ats_stage2.py
python src/clean_bls.py
python src/clean_indeed.py
python src/clean_oews_files.py
```

Then run `notebooks/01_data_prep_eda.ipynb`. The sample tables and figures on the site are rebuilt with `make_samples.py`, `make_sample_images.py` and `make_intro_figure.py`, and the site itself with `quarto render` from `site/`.

Then run `notebooks/02_clustering_pca.ipynb` with the `ai-job-market` kernel. It reads `data/processed/ats_final.csv` and `data/processed/indeed_sector.csv`, and writes the cluster labels for each posting to `data/processed/ats_clusters.csv`, a text report to `results/clustering_report.txt`, and its charts to `figures/`. It uses three modules:

- `src/text_clusters.py` — TF-IDF, k-means, hierarchical clustering and SVD helpers for the job board postings, run on the description text as-is and with each company's boilerplate removed.
- `src/cluster_plots.py` — the charts the notebook draws once for each of those two text versions.
- `src/sector_pca.py` — PCA on the Indeed sector panel, to isolate the shock common to every sector.

The Module 2 sample tables and explanatory figures on the site come from four more scripts:

- `src/make_module2_samples.py` — writes samples of the clustering and PCA inputs to `data/samples/` and draws them as PNG tables.
- `src/make_clustering_concept_figures.py` — the two explanatory figures on the Clustering page, drawn from small made-up data.
- `src/make_pca_concept_figures.py` — the two explanatory figures on the PCA page, drawn from small made-up data.
- `src/make_intro_postings_figure.py` — the software development postings chart on the Introduction page.

Then run `notebooks/03_naive_bayes_dt.ipynb` with the same kernel. It does not need the output of the first two notebooks. It reads `data/processed/ats_final.csv`, plus the raw job board exports in `data/raw/ats/` that `clean_ats.py` reads, for one check on the department column. It writes `results/nb_report.txt`, `results/dt_report.txt` and its charts to `figures/`. It uses two modules:

- `src/text_nb.py` — Naive Bayes on the posting text for three role families (forward deployed, solutions and software engineering), run on the raw descriptions, with company boilerplate removed, and with each posting's title and role phrases also masked, on one shared training and test split.
- `src/role_dt.py` — decision trees on the same postings and split, with four feature sets: all tabular columns, department removed, department and company removed, and the masked description text.

The Module 3 sample tables and explanatory figures on the site come from two more scripts, which can run before or after the notebook:

- `src/make_module3_samples.py` — writes samples of the Naive Bayes and decision tree inputs, and of each side of the training and test split, to `data/samples/` and draws them as PNG tables.
- `src/make_module3_concept_figures.py` — the two explanatory figures on each of the Naive Bayes and Decision Trees pages, drawn from small made-up data.

Module 4 starts by reading pay ranges from the description text, because most postings leave the salary field empty. Run `extract_pay_ranges.py` first, because the other three read the file it writes; those three do not depend on each other:

```
python src/extract_pay_ranges.py
python src/validate_pay_ranges.py
python src/regression_models.py
python src/role_adaboost.py
```

- `src/extract_pay_ranges.py` — reads the pay range written in each posting's description, with its currency, interval and basis, turns hourly rates into yearly ones, picks one range when a posting lists several pay zones, and writes `data/module4/pay_ranges.csv`.
- `src/validate_pay_ranges.py` — compares the pay ranges read from the text with the salary field where a posting has both, draws again the 80 text-only postings that were checked by hand and prints the text around each, counts the postings affected by the multi-zone rule and by each exclusion, and writes `results/pay_range_validation.txt`.
- `src/regression_models.py` — linear regression on the salary midpoint, taken from the salary field where it is usable and otherwise from `data/module4/pay_ranges.csv`, and logistic regression on forward deployed against the other two role families, with Naive Bayes refitted on the same label. It writes `results/regression_report.txt` and `results/regression_predictions.csv`.
- `src/role_adaboost.py` — AdaBoost on decision stumps, on the decision tree features of Module 3 and on the masked description text, with the number of rounds and the learning rate tuned together by cross-validation. It writes `results/adaboost_report.txt` and `results/adaboost_cv_curve.csv`. The tuning takes about four and a half minutes.

Then run `notebooks/04_regression_adaboost.ipynb` with the same kernel. It reads `data/module4/pay_ranges.csv` and loads `results/adaboost_cv_curve.csv` instead of repeating the AdaBoost tuning, which sits in its own cell that only runs when switched on. It prints every result and saves the result charts to `figures/`; the two scripts above write the reports.

The Module 4 sample tables and explanatory figures on the site come from two more scripts, which can run any time after `extract_pay_ranges.py`:

- `src/make_module4_samples.py` — writes samples of the linear regression, logistic regression and AdaBoost inputs, and of each side of the training and test split, to `data/samples/` and draws them as PNG tables.
- `src/make_module4_concept_figures.py` — the two explanatory figures on each of the Regression and AdaBoost pages, drawn from small made-up data.

Module 5 fits gradient boosting and XGBoost to the same postings, features and split as AdaBoost's tabular model. Both scripts read Module 4's `results/adaboost_cv_curve.csv`, and `role_xgb.py` also reads the curve `role_gbm.py` writes and the training sample `make_module5_samples.py` writes, so run them in this order:

```
python src/role_gbm.py
python src/make_module5_samples.py
python src/role_xgb.py
```

- `src/role_gbm.py` — gradient boosting on the decision tree features of Module 3, with the learning rate, tree depth and number of rounds tuned together by cross-validation, recording the accuracy after every round, and the selected model compared posting by posting with AdaBoost and with the Module 3 decision tree on all the tabular columns. It writes `results/gbm_report.txt`, `results/gbm_cv_curve.csv` and the gradient boosting result charts to `figures/`. The tuning grid takes about three minutes.
- `src/make_module5_samples.py` — writes samples of the gradient boosting and XGBoost inputs, and of each side of the training and test split, to `data/samples/` and draws them as PNG tables.
- `src/role_xgb.py` — XGBoost on the same features. Every combination of depth, learning rate and the two penalties (`reg_lambda` and `gamma`) is fitted on the training postings minus a validation slice, with XGBoost's early stopping choosing the number of rounds for each on that slice; the combination with the most validation postings right at its stopping round (ties go to the lower validation log loss) is then refitted on all the training postings for that many rounds. It also builds a comparison table of 19 models on the same test postings: every earlier model that answers the same three-way question, each refitted and checked against its published accuracy, plus a multinomial logistic regression on the masked description text. It writes `results/xgb_report.txt`, `results/xgb_cv_curve.csv` and the XGBoost result charts to `figures/`. The tuning grid takes about two minutes, and a full run about two and a half.

Then run `notebooks/05_gradient_boosting_xgboost.ipynb` with the same kernel. It loads the two saved curves, and XGBoost's early-stopping table from `results/xgb_report.txt`, instead of repeating the tuning, so it runs in about half a minute. Setting `RUN_GRID_SEARCH = True` in its first code cell re-runs both grids in full, which adds about five minutes. It prints every result and draws the result charts without saving them; the two scripts above write the reports and the figures.

The Module 5 explanatory figures on the site, and the two figures on the Conclusions page, come from two more scripts:

- `src/make_module5_concept_figures.py` — the two explanatory figures on each of the Gradient Boosting and XGBoost pages, drawn from small made-up data, with the XGBoost leaf outputs, split gains and pruning thresholds checked against XGBoost itself.
- `src/make_conclusions_figures.py` — the two figures on the Conclusions page, drawn with plain labels from the same data as two of the Data Prep & EDA figures.

## What is not in the repository

`data/raw/` and `data/interim/` are gitignored, along with three processed files that are too large to track: `hn_postings.csv` (125 MB), `hn_clean.csv` (177 MB) and `indeed_metro.csv` (112 MB). The fetch and clean scripts regenerate all of them. Small raw and cleaned samples of every source are committed in `data/samples/`, so the shape of the data can be seen without downloading anything. Among them, `ats_raw_sample.csv` and `indeed_sector_raw_sample.csv` are the 20-row raw samples linked from the Clustering, PCA, Naive Bayes and Decision Trees pages. `clustering_input_sample.csv` and `pca_input_sample.csv` show ten rows of the matrices the clustering and PCA are run on, and `clustering_before_sample.csv` and `pca_before_sample.csv` show the same rows before TF-IDF and standardising. `nb_input_sample.csv`, `nb_train_sample.csv` and `nb_test_sample.csv` show ten rows each of the Naive Bayes input and of its training and test sets, and `dt_input_sample.csv`, `dt_train_sample.csv` and `dt_test_sample.csv` do the same for the decision trees. `reg_input_sample.csv`, `reg_train_sample.csv` and `reg_test_sample.csv` show ten rows each of the linear regression input and of its training and test sets, and `reg_logistic_sample.csv` ten rows of the logistic regression input. `ab_input_sample.csv` shows the one-hot encoding step for AdaBoost, and `ab_train_sample.csv` and `ab_test_sample.csv` show encoded training and test rows. Gradient boosting and XGBoost read exactly the data AdaBoost reads, so `gb_input_sample.csv`, `gb_train_sample.csv` and `gb_test_sample.csv`, and `xgb_input_sample.csv`, `xgb_train_sample.csv` and `xgb_test_sample.csv`, hold the same ten postings, encoded the same way, under each model's own name.

## Course

CSCI 5612 Machine Learning for Data Science, CU Boulder, Fall 2026.
