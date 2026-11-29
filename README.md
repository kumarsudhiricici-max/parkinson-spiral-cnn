# Parkinson Spiral Research Prototype

A Streamlit research prototype for spiral-drawing image analysis using a 2D CNN and classical machine-learning baselines.

## Models

- **CNN** — learns image patterns directly from 128 × 128 grayscale spiral drawings.
- **SVM**
- **Random Forest**
- **XGBoost**

The classical models use handcrafted geometric and contour features. The CNN uses the image tensor directly.

## Evaluation protocol

Training uses participant-separated partitions:

1. **Fit set:** fits model parameters.
2. **Validation set:** selects each model's decision threshold and selects the primary model.
3. **Held-out test set:** reports final performance after model selection; it is not used to select the winning model.

The primary model is selected using validation balanced accuracy, with validation ROC-AUC as a tie-breaker. Test metrics are written to `models/test_metrics.csv`; validation metrics are written to `models/validation_metrics.csv`. Per-model thresholds and the selected model are stored in `models/metadata.json`.

This protocol is only reliable if the participant ID extraction is correct. The default `infer_subject()` recognizes common names such as `P001_trial1`, `subject_001_trial2`, and numeric names such as `0068-3.jpg`. **Review and adapt this function to your dataset's naming scheme before reporting research results.** If repeated drawings from one participant are treated as separate subjects, the evaluation can suffer from participant leakage.

## Dataset format

Upload a ZIP with this structure:

```text
dataset.zip
├── control/
│   ├── subject01_spiral.png
│   └── ...
└── parkinson/
    ├── subject101_spiral.png
    └── ...
```

If a participant has multiple drawings, use a consistent participant identifier in every filename.

## Install and run

Python 3.10 or 3.11 is recommended for TensorFlow compatibility.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Outputs

After training, the `models/` directory contains:

- `cnn.keras` — trained CNN
- `svm.joblib`, `random_forest.joblib`, `xgboost.joblib`
- `validation_metrics.csv` — model-selection metrics
- `test_metrics.csv` — held-out test metrics
- `metadata.json` — selected model and validation-derived thresholds
- `heldout_predictions.csv` — selected model's test predictions
- `figures/` — evaluation plots

## Research and clinical limitations

This is an academic research prototype, not a medical diagnostic system. Displayed model scores are not clinical probabilities. Do not use this application to diagnose or rule out Parkinson's disease.

A small or unrepresentative dataset can produce unstable estimates. Report participant counts, class balance, skipped images, confidence intervals and limitations. Consider nested/grouped cross-validation and external validation on an independent dataset before making scientific claims.
