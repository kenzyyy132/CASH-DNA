# Academic checklist and reference review

**Scope.** The linked repository was empty when cloned. The final inventory contained the generated project on main and no uploaded reference materials. The only supplied text was the project brief. ML_Project_Requirements_Final.pdf, ML_Project_Ideas.pdf, Tasks 1–3, lecture slides and labs were unavailable. No claim of PDF compliance or matching the instructors’ exact style is possible. The checks below use the eight sections in the brief.

**Reviewed sources.** The pasted brief calls for one numbered, executed notebook with explanations, pandas inspection, IQR and EDA, leakage-safe preprocessing, five-fold comparison, GridSearchCV, held-out evaluation, XAI and an application. The [UCI description](https://archive.ics.uci.edu/dataset/267/banknote+authentication) and unchanged source text establish the schema and attribution. The notebook uses pandas and NumPy for checks, Seaborn and Matplotlib for figures, scikit-learn pipelines, cross_validate, cross_val_predict, GridSearchCV and permutation_importance, joblib for the model and Streamlit for review. Median replacement provides local sensitivity without a SHAP dependency.

| Requirement | Location | Evidence | Status |
|---|---|---|---|
| 1. Problem and data | Notebook 1–2, DATA_DICTIONARY.md | 1,372 rows, four continuous inputs, two target codes | Implemented. Code key unknown |
| 2. Cleaning | Notebook 2–3, split.csv | 24 repeats removed, no conflicting labels, IQR flags retained | Verified |
| 3. EDA | Notebook 3, results/*.png | Class summaries, histograms, grouped boxes, correlations, VIF and pairplot | Verified |
| 4. Preprocessing and features | Notebook 4–6, features.csv | Stratified 1,078/270, fold scaling, six interactions compared | Verified |
| 5. Training | Notebook 5–7, folds.csv, grid CSVs | Baseline, three defaults, three tuned models, 52 configurations | Verified |
| 6. Evaluation and reliability | Notebook 7–9, predictions.csv, report.csv | Two KNN development misses, 270/270 held-out predictions, independent score reconstruction | Verified on this split |
| 7. XAI | Notebook 8 and 10, importance.csv, local.csv | Five-fold permutation and two median replacement examples | Verified |
| 8. Application and submission | app.py, tests, DEMO_RECORDING.md, COLAB_HANDOVER.md | 12 tests passed and [Chrome smoke check](https://github.com/kenzyyy132/CASH-DNA/actions/runs/49893646833) passed | App ready for review. No deployment, recording or submission. Hosted Colab untested |
| Official requirements and teaching references | Course files | Absent from accessible repository | Pending upload and comparison |

The first cloud run caught an input-name check before test scoring. The identity step now preserves names without changing values. The successful [training run](https://github.com/kenzyyy132/CASH-DNA/actions/runs/49892715860) produced the shipped notebook and model. Streamlit's chart dependency emitted a nonfatal Altair theme deprecation warning.