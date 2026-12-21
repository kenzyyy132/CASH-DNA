# CASH DNA | Official requirements checklist

<!-- academic-cover -->
### Explainable Banknote Authentication Using Machine Learning

**Egyptian Chinese University (ECU) · Machine Learning**

**Prepared by**<br>
Kenzy Amir Mahmoud<br>
Mohammad Mostafa Shalaby

**Supervised by**<br>
Dr. Noha Yehia — Course Instructor<br>
Eng. Doha Khaled — Teaching Assistant
<!-- /academic-cover -->

Checked against all five pages of the [official project requirements](https://github.com/kenzyyy132/CASH-DNA/blob/5793daba35484a16284cbaee2c25df0e7c00806a/ML_Project_Requirements_Final.pdf). Section numbers refer to [CASH_DNA.ipynb](../notebooks/CASH_DNA.ipynb). In [n] identifies a saved execution number. The applicable task is supervised binary classification.

| PDF | Mandatory check | Exact location and evidence | Status |
|---|---|---|---|
| p. 1 · 01 | Problem, beneficiaries, use, purpose of ML, output and measurable goals | §1, Overview and Live Prediction. Analysts and students enter four image statistics, inspect a code and score and review supporting measurements. Beat majority macro F1 and aim for 97% test accuracy. | Met |
| 01 | Source, collection, rights, limitations | §1 and [report](FINAL_REPORT.md). UCI DOI, CC BY 4.0, camera, resolution, wavelets and limits on specimen independence. | Met |
| 01 | Load, inspect random rows, dimensions, names, types, distinct counts and descriptive statistics | §§1–3, In [1], [3], [4]. Original shape 1,372 × 5, development sample and descriptive table. | Met |
| 01 | Task, inputs, target, class frequencies, IDs, privacy and leakage | §§1–2, In [1]–[3] and [dictionary](DATA_DICTIONARY.md). No personal or specimen IDs. Source row excluded. Original classes 762/610. Code meaning documented via published author correspondence; UCI catalogue has no explicit key. | Met |
| 02 | Missing, invalid, inconsistent or contradictory data and justified treatment | §2, In [2]. Checks numeric types, finiteness, allowed codes and grouped labels. No repairs or imputation required. | Met |
| 02 | Duplicates and before/after quality | §2, In [2]–[3]. 24 exact repeats excluded, 1,348 distinct vectors retained, zero overlap. | Met |
| 02 | Outlier detection and decision | §3, In [4]. Development IQR and boxes flag 53 curtosis and 27 entropy observations. Keep plausible tails. | Met |
| p. 2 · 03A | Distributions, spread and categorical counts | §3, In [4]. Four histograms, boxplots and target counts. All inputs continuous. | Met |
| 03B | Correlations, scatter, target comparisons and grouped statistics | §3, In [5]. Heatmap, pairwise scatter, grouped boxes and means, medians and SD. | Met |
| 03C | Collinearity, unusual or invalid combinations and rare groups | §3, In [4]–[5] and accompanying discussion. Maximum VIF 3.58. No multiple IQR flags or documented forbidden combinations. Neither class rare (590/488). | Met |
| 03D | Three or more findings, figure interpretation, feature decisions and risk | §3 after In [4]–[5]. Variance separation, skewness differences, similar entropy means and shared information motivate scaling, joint features and caution over attribution. | Met |
| p. 3 · 04 | X/y, split, balance and training-only transformations | §§2, 4–5, In [3], [6]–[7]. Seed 42, stratified 1,078/270. No resampling, imputation or encoding needed. Scaling fitted within KNN folds. | Met |
| 04 | Record and justify additions, modifications and removals. Compare validation | §§4, 6, In [6], [8]. Six products, KNN scaling and no original removals. [Feature comparison](../results/features.csv) favours four original inputs for KNN. | Met |
| 05 | Three justified algorithms, common inputs, default baselines and suitable CV | §§4–5, In [6]–[7]. Distance vote, single threshold tree and randomized ensemble plus majority. Same five disjoint stratified folds. | Met |
| 05 | Training-only search, default vs tuned metrics, runtime, complexity and selection | §§6–8, In [8]–[10]. 12/24/16 configurations. [Comparison](../results/comparison.csv) records time and stored rows or nodes. Three-neighbour KNN leads mean validation macro F1 at 0.99813. | Met |
| p. 4 · 06 | Validation selection, untouched test, classification metrics and confusion matrix | §§8–9, In [10]–[11]. Locked before test. Accuracy, precision, recall, F1 and ROC AUC all 1.0. Diagonal 148 and 122. | Met |
| 06 | Error analysis and score reliability | §§7, 9, In [9], [11]. Two out-of-fold KNN errors (349 and 694), no test errors. Only unanimous test votes, no calibration evidence for split votes. | Met |
| 07 | Appropriate global and local explanations, visual and plain-language interpretation | §§8, 10–11, In [10], [12]. Validation permutation bars and median replacement for rows 131 and 1164. | Met |
| 07 | Domain comparison, bias and limits | §§8, 10–11. Texture, spread, asymmetry, capture conditions, correlated inputs and noncausal interpretation. | Met |
| p. 5 · 08 | Save, reload and verify full preprocessing and classifier | §§8–9, In [10]–[11], model.joblib, test_reload_and_metrics. Original schema, scaler and classifier reloaded. | Met |
| 08 | Use-case interface, schema, required values, type, missingness, ranges and friendly errors | [app.py](../app.py), validate and prediction. Four ordered finite values, missing/invalid errors and development-range warning. No categorical fields. | Met |
| 08 | Understandable output, XAI and appropriate score label | Live Prediction shows genuine/forged interpretation, numerical class, uncalibrated vote score and local changes. Model Performance shows global importance. | Met |
| 08 | Online deployment or reproducible local launch | [README](../README.md), Python 3.12 and requirements.txt. Local launch option used. | Met |
| Submission | Organized source, provenance, dependencies, written workflow, baseline and tuned results, errors, reliability and XAI | [Report](FINAL_REPORT.md), notebook §§1–11, data/, results/, tests/ and requirements.txt. | Met |
| Submission | Fitted pipeline, working app, launch guide and short demo | [Saved pipeline](../results/model.joblib), app.py, README and [recorded demonstration](CASH_DNA_demo.mp4). | Met |

Regression and clustering outputs are conditional on those task types. PCA, extra EDA dashboards and specific explanation packages are optional. The brief accepts another suitable explanation method.

## Course-level comparison

- [Task 2](https://github.com/kenzyyy132/CASH-DNA/blob/5793daba35484a16284cbaee2c25df0e7c00806a/task_2_machine.ipynb) uses pandas inspection, feature roles, leakage assertions, a changes table and a stratified 80/20 split with seed 42. Our numerical inputs include negative values, so the study-hours logarithm is unsuitable. The function that collects scores is denser than Task 2 but stays in the notebook.
- [Task 3](https://github.com/kenzyyy132/CASH-DNA/blob/5793daba35484a16284cbaee2c25df0e7c00806a/task_3.ipynb) uses the same three classifiers, pipelines, cross_validate, cross_val_predict, GridSearchCV and joblib. It keeps groups together. CASH DNA first collapses exact copies and checks fold disjointness. Macro F1 here gives equal class weight. Binary ROC uses one score column.
- Both uploaded RAR archives have identical SHA-256 hashes. Reviewed the Penguins notebook, Streamlit source and 64-page guide from one copy. The example uses IQR, VIF, product features, permutation importance and single-feature replacement. The guide covers reliability on p. 38, XAI on pp. 47–51 and delivery on p. 64. Its extra task types are examples.
- Naive Bayes, Neural Networks and Unsupervised ML slides cover classifier comparison, generalization and learning without labels. They introduce no additional required model for this labelled task. No separate Task 1 or ideas file appeared in this upload.

## Historical verification (before the label/documentation revision)

[Verification run](https://github.com/kenzyyy132/CASH-DNA/actions/runs/49898559949). The 12 executed code cells, outputs and ten figures match the pre-audit version. All cells compile. The fitted model, split, raw file and saved results are unchanged. No training, deployment or submission was performed during this audit.