# VAT Taxpayer Behaviour Analytics

## Project contents
- `Data_Cleaning.ipynb` — source validation, return flags, amendment treatment, observed history and final-return panel.
- `Data_Analysis.ipynb` — financial EDA, taxpayer-month feature engineering, taxpayer profiles, K-Means K=2 to 6, sample K-Means/Agglomerative comparison K=2 to 6, and aggregate exports.
- `Data_Visualisation.ipynb` — descriptive and cluster visualisations.
- `VAT_History_Aware_Clustering.ipynb` — history-aware taxpayer clustering and evaluation.
- `src/config.py` — project configuration.
- `src/pipeline.py` — reusable data-processing pipeline.
- `src/run_workflow.py` — workflow execution script.

## Required execution order
1. Run `Data_Cleaning.ipynb`.
2. Run `Data_Analysis.ipynb`.
3. Run `VAT_History_Aware_Clustering.ipynb`.
4. Run `Data_Visualisation.ipynb`.

## Important model interpretation
- K-Means is evaluated on the full taxpayer-profile dataset for K=2,3,4,5,6.
- K-Means and Agglomerative are compared on the same reproducible sample for K=2,3,4,5,6. This is a fairer method comparison, but Agglomerative results remain sample-based.
- Education recommendations are transparent rule-based candidate topics, not proof of a taxpayer's knowledge gap, wrongdoing or non-compliance.
- Gaps between observed panel months are not missed statutory filings.
