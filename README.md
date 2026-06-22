# Telecom Customer Churn Prediction — End-to-End ML Project

Predict which customers are about to churn so the retention team can act first.
Built with the algorithms covered in the course (Logistic Regression, Decision
Tree, KNN, Random Forest, Gradient Boosting) and organized around CRISP-DM.

## Deliverables
| File | What it is |
|------|------------|
| `churn_prediction.ipynb` | **Jupyter notebook** — full analysis with executed outputs |
| `Churn_ML_Report.docx` | **Word report** — technical solution write-up for the committee |
| `Churn_ML_Executive_Slides.pptx` | **Executive slides** — 7-slide decision deck |

## Headline result
- Best model: **Logistic Regression** — ROC-AUC **0.77**, recall **76%** on churners
- Estimated **net benefit ~$86K** on the held-out test set (**ROI ≈ 3.4x**)

## Reproduce from scratch
```bash
pip install pandas numpy scikit-learn matplotlib seaborn python-docx python-pptx nbformat nbconvert joblib
python generate_data.py        # -> data/telco_churn.csv
python run_analysis.py         # -> figures/*.png, figures/metrics.json
python build_notebook.py       # -> churn_prediction.ipynb
python -m nbconvert --to notebook --execute --inplace churn_prediction.ipynb
python build_report.py         # -> Churn_ML_Report.docx
python build_slides.py         # -> Churn_ML_Executive_Slides.pptx
```

## CRISP-DM coverage
1. **Business understanding** — retention is 5–7x cheaper than acquisition; need early risk ranking
2. **Data understanding** — ~7k customers, 19 features; cleaned blanks, duplicates, missing values
3. **Data preparation** — leak-proof scaling + one-hot encoding pipeline
4. **Modeling** — 5 classifiers on a stratified 20% test set
5. **Evaluation** — selected on ROC-AUC + recall; cost/benefit in dollars
6. **Deployment** — joblib + FastAPI + Docker, drift monitoring, monthly retrain, governance

> Data is a reproducible synthetic dataset that mirrors the IBM Telco Churn schema
> (no internet required); all relationships are engineered to be realistically learnable.
