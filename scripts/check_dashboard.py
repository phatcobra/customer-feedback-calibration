"""Check the dashboard against the synthetic example without starting a server."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
EXPECTED = {
    "Reviews": "303",
    "Anomalies flagged": "3",
}


def main():
    dashboard = AppTest.from_file(str(APP), default_timeout=60).run()
    if dashboard.exception:
        raise RuntimeError(dashboard.exception[0].message)
    metrics = {metric.label: metric.value for metric in dashboard.metric}
    for label, expected in EXPECTED.items():
        if metrics.get(label) != expected:
            raise ValueError(f"{label}: expected {expected}, got {metrics.get(label)}")
    print(f"Dashboard metrics verified: {EXPECTED}")


if __name__ == "__main__":
    main()
