"""
test_pipeline.py
----------------
Unit and integration tests for the log anomaly detection pipeline.
Run with: pytest tests/test_pipeline.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from ingest.log_parser import parse_line, parse_text, LogRecord
from ml.isolation_forest import LogAnomalyDetector
from llm.summarizer import summarize_anomalies, _rule_based_summary


# ---------------------------------------------------------------------------
# Parser tests
# ---------------------------------------------------------------------------

NORMAL_LINE = "2024-01-15 08:00:01 INFO  service=auth-service cpu=12.3 mem=45.1 latency_ms=23 status=200"
ANOMALY_LINE = "2024-01-15 08:01:03 ERROR service=payment-service cpu=95.1 mem=94.7 latency_ms=5400 status=503"
BAD_LINE = "this is not a log line"


def test_parse_normal_line():
    rec = parse_line(NORMAL_LINE)
    assert rec is not None
    assert rec.service == "auth-service"
    assert rec.cpu == 12.3
    assert rec.level == "INFO"
    assert rec.status == 200
    assert rec.level_numeric == 0


def test_parse_anomaly_line():
    rec = parse_line(ANOMALY_LINE)
    assert rec is not None
    assert rec.service == "payment-service"
    assert rec.cpu == 95.1
    assert rec.latency_ms == 5400
    assert rec.status == 503
    assert rec.level_numeric == 2


def test_parse_bad_line_returns_none():
    rec = parse_line(BAD_LINE)
    assert rec is None


def test_parse_empty_line_returns_none():
    rec = parse_line("")
    assert rec is None


def test_parse_text_multiple_lines():
    text = f"{NORMAL_LINE}\n{BAD_LINE}\n{ANOMALY_LINE}"
    records = parse_text(text)
    assert len(records) == 2


def test_feature_vector_length():
    rec = parse_line(NORMAL_LINE)
    features = rec.to_features()
    assert len(features) == 5


# ---------------------------------------------------------------------------
# ML model tests
# ---------------------------------------------------------------------------

def make_records(n_normal=50, n_anomaly=5):
    """Generate synthetic log records for testing."""
    import random
    random.seed(42)
    records = []
    # Normal records
    for i in range(n_normal):
        line = (f"2024-01-15 08:00:{i:02d} INFO  service=test-service "
                f"cpu={random.uniform(10, 25):.1f} "
                f"mem={random.uniform(40, 60):.1f} "
                f"latency_ms={random.randint(15, 80)} "
                f"status=200")
        rec = parse_line(line)
        if rec:
            records.append(rec)
    # Anomalous records
    for i in range(n_anomaly):
        line = (f"2024-01-15 09:00:{i:02d} ERROR service=test-service "
                f"cpu={random.uniform(85, 99):.1f} "
                f"mem={random.uniform(88, 99):.1f} "
                f"latency_ms={random.randint(2000, 8000)} "
                f"status=500")
        rec = parse_line(line)
        if rec:
            records.append(rec)
    return records


def test_model_fit_and_predict():
    records = make_records()
    detector = LogAnomalyDetector(contamination=0.08)
    detector.fit(records)
    is_anomaly, scores = detector.predict(records)
    assert len(is_anomaly) == len(records)
    assert len(scores) == len(records)
    assert any(is_anomaly), "Expected at least one anomaly to be detected"


def test_model_detects_known_anomalies():
    records = make_records(n_normal=80, n_anomaly=8)
    detector = LogAnomalyDetector(contamination=0.08)
    detector.fit(records)
    # Predict only on the anomalous ones (last 8)
    anomalous_only = records[-8:]
    is_anomaly, _ = detector.predict(anomalous_only)
    detected = sum(is_anomaly)
    # Expect majority of obvious anomalies to be caught
    assert detected >= 5, f"Expected >=5 detections, got {detected}"


def test_model_not_fitted_raises():
    detector = LogAnomalyDetector()
    records = make_records(n_normal=5)
    with pytest.raises(RuntimeError, match="not fitted"):
        detector.predict(records)


# ---------------------------------------------------------------------------
# Summarizer tests
# ---------------------------------------------------------------------------

def test_rule_based_summary_no_anomalies():
    result = summarize_anomalies([])
    assert result == "No anomalies detected."


def test_rule_based_summary_with_anomalies():
    records = make_records(n_normal=0, n_anomaly=3)
    summary = _rule_based_summary(records)
    assert "Root Cause" in summary
    assert "Impact" in summary
    assert "Suggested Action" in summary
    assert "test-service" in summary


def test_summarize_anomalies_fallback():
    """summarize_anomalies should not raise even without OPENAI_API_KEY."""
    import os
    os.environ.pop("OPENAI_API_KEY", None)
    records = make_records(n_normal=0, n_anomaly=3)
    result = summarize_anomalies(records)
    assert len(result) > 0
