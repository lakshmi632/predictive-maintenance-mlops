import os
import pandas as pd
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

REFERENCE_PATH = "artifacts/reference_data.parquet"
LOG_PATH = "artifacts/production_logs.csv"
REPORT_HTML_PATH = "artifacts/drift_report.html"

NUMERICAL_COLS = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "prediction_prob",
]
CATEGORICAL_COLS = ["Type_H", "Type_L", "Type_M"]


def evaluate_drift(min_samples: int = 30) -> dict:
    if not os.path.exists(LOG_PATH):
        return {"status": "insufficient_data", "message": "No production logs recorded yet."}

    current_df = pd.read_csv(LOG_PATH)
    if len(current_df) < min_samples:
        return {
            "status": "insufficient_data",
            "message": f"Need at least {min_samples} logged predictions (currently {len(current_df)}).",
        }

    reference_df = pd.read_parquet(REFERENCE_PATH)

    # Align columns strictly to reference dataset
    current_aligned = current_df[reference_df.columns]

    data_def = DataDefinition(
        numerical_columns=NUMERICAL_COLS,
        categorical_columns=CATEGORICAL_COLS,
    )

    ref_dataset = Dataset.from_pandas(reference_df, data_definition=data_def)
    cur_dataset = Dataset.from_pandas(current_aligned, data_definition=data_def)

    report = Report([DataDriftPreset()], include_tests=True)
    snapshot = report.run(current_data=cur_dataset, reference_data=ref_dataset)
    snapshot.save_html(REPORT_HTML_PATH)

    result_dict = snapshot.dict()
    drifted_columns = []
    for metric in result_dict.get("metrics", []):
        value = metric.get("value", {})
        if isinstance(value, dict) and value.get("drift_detected"):
            col_name = metric.get("metric_name", "")
            drifted_columns.append(col_name)

    return {
        "status": "evaluated",
        "samples_analyzed": len(current_aligned),
        "drift_detected": len(drifted_columns) > 0,
        "drifted_metrics": drifted_columns,
        "report_path": REPORT_HTML_PATH,
    }