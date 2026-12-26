import joblib
import numpy as np
import pandas as pd
from preprocessing import ROOT, input_path

def main():
    model = joblib.load(ROOT / "models" / "freight_rate.joblib")
    loads = pd.read_csv(input_path("validation.csv"))
    template = pd.read_csv(input_path("validation-predictions-template.csv"))
    assert len(loads) == len(template) == 12000
    assert loads.load_id.is_unique and template.load_id.is_unique
    assert loads.load_id.notna().all() and template.load_id.notna().all()
    assert set(loads.load_id) == set(template.load_id)
    predictions = pd.Series(model.predict(loads), index=loads.load_id)
    result = template[["load_id"]].copy()
    result["predicted_rate"] = result.load_id.map(predictions)
    assert np.isfinite(result.predicted_rate).all() and (result.predicted_rate > 0).all()
    assert result.load_id.equals(template.load_id)
    result.to_csv(ROOT / "validation_predictions.csv", index=False)
    print("Saved", len(result), "predictions")

if __name__ == "__main__":
    main()
