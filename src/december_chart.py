import subprocess
import sys
import joblib
import pandas as pd
from preprocessing import ROOT, input_path

def main():
    model = joblib.load(ROOT / "models" / "freight_rate.joblib")
    december = pd.read_csv(input_path("december-chart-inputs.csv"))
    december["predicted_rate"] = model.predict(december)
    path = ROOT / "outputs" / "december_predictions.csv"
    december.to_csv(path, index=False)
    subprocess.run([sys.executable, str(ROOT / "score.py"), "--predictions",
                    str(ROOT / "validation_predictions.csv"), "--december-predictions",
                    str(path), "--output-dir", str(ROOT / "outputs" / "charts")], check=True)

if __name__ == "__main__":
    main()
