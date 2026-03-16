"""
main.py
-------
FastAPI application exposing the log anomaly detection pipeline.

Endpoints:
  POST /analyze   — analyze raw log text, return anomalies + LLM summary
  POST /train     — retrain the model from a provided log file path
  GET  /health    — health check
"""

import os
import sys
from pathlib import Path
from typing import List, Optional

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ingest.log_parser import parse_text, parse_file, LogRecord
from ml.isolation_forest import LogAnomalyDetector, train_from_file
from llm.summarizer import summarize_anomalies

app = FastAPI(
    title="LLM Log Anomaly Detector",
    description="AI-powered system log analysis: ML anomaly detection + LLM root-cause summarization.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Global model — loaded once at startup
# ---------------------------------------------------------------------------
MODEL_PATH = Path("models/isolation_forest.pkl")
detector: Optional[LogAnomalyDetector] = None


@app.on_event("startup")
def load_model():
    global detector
    if MODEL_PATH.exists():
        try:
            detector = LogAnomalyDetector.load()
            print("[Startup] Model loaded from disk.")
        except Exception as e:
            print(f"[Startup] Could not load model: {e}. Train via POST /train first.")
    else:
        print("[Startup] No saved model found. Training on sample data...")
        try:
            detector = train_from_file("data/sample_logs.txt", save=True)
        except Exception as e:
            print(f"[Startup] Auto-train failed: {e}")


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    logs: str  # raw log text, one entry per line

class AnomalyRecord(BaseModel):
    timestamp: str
    level: str
    service: str
    cpu: float
    mem: float
    latency_ms: float
    status: int
    anomaly_score: float

class AnalyzeResponse(BaseModel):
    total_lines: int
    anomaly_count: int
    anomalies: List[AnomalyRecord]
    summary: str

class TrainRequest(BaseModel):
    log_file_path: str

class TrainResponse(BaseModel):
    message: str
    records_trained: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": detector is not None and detector.is_fitted}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    if detector is None or not detector.is_fitted:
        raise HTTPException(status_code=503, detail="Model not ready. POST /train first.")

    records = parse_text(request.logs)
    if not records:
        raise HTTPException(status_code=400, detail="No parseable log lines found in input.")

    is_anomaly, scores = detector.predict(records)

    anomalous_records = []
    anomaly_output = []
    for rec, flag, score in zip(records, is_anomaly, scores):
        if flag:
            anomalous_records.append(rec)
            anomaly_output.append(AnomalyRecord(
                timestamp=str(rec.timestamp),
                level=rec.level,
                service=rec.service,
                cpu=rec.cpu,
                mem=rec.mem,
                latency_ms=rec.latency_ms,
                status=rec.status,
                anomaly_score=round(score, 4),
            ))

    summary = summarize_anomalies(anomalous_records)

    return AnalyzeResponse(
        total_lines=len(records),
        anomaly_count=len(anomaly_output),
        anomalies=anomaly_output,
        summary=summary,
    )


@app.post("/train", response_model=TrainResponse)
def train(request: TrainRequest):
    global detector
    path = request.log_file_path
    if not Path(path).exists():
        raise HTTPException(status_code=404, detail=f"Log file not found: {path}")
    try:
        records = parse_file(path)
        detector = LogAnomalyDetector()
        detector.fit(records)
        detector.save()
        return TrainResponse(
            message="Model retrained and saved successfully.",
            records_trained=len(records),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
