# Freight Rate Prediction Challenge

Predict posted freight rates in USD using labeled January–October 2025 loads. The final 12,000 unlabeled loads span November–December 2025.

## Installation

Use Python 3.11 or newer and install dependencies:

    python -m pip install -r requirements.txt

Run these commands from the project root:

    python src/train.py
    python src/predict.py
    python src/december_chart.py
    python src/report.py

Training compares a median baseline, Extra Trees and histogram gradient boosting with an identical chronological split: January–August for training and September–October for holdout. Selection uses MAE, with RMSE and R² also recorded. The selected pipeline is refitted on all 48,000 labeled rows. Final validation labels are unknown and unused.

The shared feature contract uses pickup, delivery, equipment, distance, weight and cyclical calendar features. Missing or nonpositive weights are imputed; unknown cities receive a dedicated encoding. IDs, target, quote signal, market index and coordinates are excluded to maintain a consistent contract with the fixed December inputs.

## Project outputs

- data/ contains original assessment CSVs; scripts also support the original root layout.
- src/preprocessing.py defines the feature pipeline.
- src/train.py builds the models, model comparison, EDA and serialized pipeline.
- src/predict.py creates validation_predictions.csv using template order.
- src/december_chart.py predicts the 31 December rows and invokes the original score.py.
- src/report.py builds the report using actual saved metrics and charts.
- models/freight_rate.joblib is the final trained pipeline.
- outputs/model_comparison.csv and outputs/analysis.json record actual metrics and EDA.
- outputs/december_predictions.csv holds the completed fixed December data.
- outputs/charts/candidate_december.png is the official scorer chart.
- reports/ML_Engineer_Assessment_Report.pdf is the technical report.

To rerun scoring independently:

    python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir outputs/charts

Spotter calculates final validation metrics after submission. Submit the project repository, validation_predictions.csv, report and 2–3 minute Loom link as specified in the supplied assessment PDF.
