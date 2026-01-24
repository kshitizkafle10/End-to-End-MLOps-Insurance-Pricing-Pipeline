from __future__ import annotations

from pathlib import Path
import pandas as pd

# Evidently imports (compatible with new + old APIs)
try:
    # Evidently 0.7+ (new API)
    from evidently import Report
    from evidently.presets import DataDriftPreset
except Exception:
    # Evidently <= 0.6.x (old API)
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
CURRENT_PATH = PROJECT_ROOT / "data" / "monitoring" / "prediction_log.csv"
OUT_PATH = PROJECT_ROOT / "reports" / "data_drift_report.html"

TARGET_COL = "personalised_price"


def main() -> None:
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Missing reference data: {REFERENCE_PATH}")

    if not CURRENT_PATH.exists():
        raise FileNotFoundError(
            f"Missing current monitoring data: {CURRENT_PATH}\n"
            "Call the /predict endpoint a few times to create it."
        )

    reference = pd.read_csv(REFERENCE_PATH)
    current_raw = pd.read_csv(CURRENT_PATH)

    feature_cols = [c for c in reference.columns if c != TARGET_COL]
    current = current_raw.reindex(columns=feature_cols)

    report = Report([DataDriftPreset()])

    # Run report (new API returns an eval object; old API stores inside report)
    try:
        eval_result = report.run(current, reference)  # new API style :contentReference[oaicite:2]{index=2}
    except TypeError:
        # old API style
        eval_result = report.run(current_data=current, reference_data=reference, column_mapping=None)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save HTML (new API: eval_result.save_html, old API: report.save_html)
    if eval_result is not None and hasattr(eval_result, "save_html"):
        eval_result.save_html(str(OUT_PATH))
    else:
        report.save_html(str(OUT_PATH))

    print(f"✅ Drift report saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
