import os
import sys
import asyncio
import threading
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(__file__))

from pipeline import run_full_pipeline

app = FastAPI(
    title="AML Detection API",
    description="Graph-Based Money Laundering Detection with GNN + Federated Learning",
    version="1.0.0",
    root_path="/ml"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RiskScoreEntry(BaseModel):
    account: str
    risk_score: float
    is_suspicious: bool


class ImportantNode(BaseModel):
    account: str
    combined_score: float
    degree: int
    risk_score: float


class TrainingStep(BaseModel):
    epoch: int
    loss: float
    accuracy: float


class DetectionResult(BaseModel):
    status: str
    suspicious_accounts: List[str]
    total_suspicious: int
    total_accounts: int
    total_transactions: int
    accuracy: float
    confusion_matrix: List[List[int]]
    risk_scores: List[RiskScoreEntry]
    important_nodes: List[ImportantNode]
    training_log: List[TrainingStep]
    threshold: float
    model_info: str


class StatusResult(BaseModel):
    status: str
    message: str
    ready: bool


_pipeline_result = None
_pipeline_running = False
_pipeline_error = None


def run_pipeline_background():
    global _pipeline_result, _pipeline_running, _pipeline_error
    try:
        _pipeline_running = True
        result = run_full_pipeline()
        _pipeline_result = result
        _pipeline_error = None
    except Exception as e:
        _pipeline_error = str(e)
        print(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        _pipeline_running = False


@app.on_event("startup")
async def startup_event():
    thread = threading.Thread(target=run_pipeline_background, daemon=True)
    thread.start()


@app.get("/api/status", response_model=StatusResult)
async def get_status():
    global _pipeline_result, _pipeline_running, _pipeline_error

    if _pipeline_error:
        return StatusResult(
            status="error",
            message=f"Pipeline failed: {_pipeline_error}",
            ready=False
        )
    elif _pipeline_running:
        return StatusResult(
            status="running",
            message="Pipeline is training the GNN model. This may take 1-2 minutes...",
            ready=False
        )
    elif _pipeline_result is not None:
        return StatusResult(
            status="ready",
            message="Detection pipeline is ready",
            ready=True
        )
    else:
        return StatusResult(
            status="initializing",
            message="Starting up...",
            ready=False
        )


@app.get("/api/detect", response_model=DetectionResult)
async def detect(threshold: float = 0.3):
    global _pipeline_result, _pipeline_running, _pipeline_error

    if _pipeline_error:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {_pipeline_error}")

    if _pipeline_running:
        raise HTTPException(
            status_code=202,
            detail="Model is still training. Please try again in a moment."
        )

    if _pipeline_result is None:
        raise HTTPException(status_code=503, detail="Pipeline not ready yet. Please wait.")

    result = _pipeline_result

    from pipeline import compute_risk_scores, get_important_nodes

    risk_scores, suspicious_accounts = compute_risk_scores(
        result["model"], result["data"], result["nodes"], threshold=threshold
    )
    important_nodes = get_important_nodes(result["G"], result["nodes"], risk_scores, top_k=10)

    sorted_risk = sorted(risk_scores.items(), key=lambda x: -x[1])

    risk_entries = [
        RiskScoreEntry(
            account=acc,
            risk_score=score,
            is_suspicious=score > threshold
        )
        for acc, score in sorted_risk[:100]
    ]

    important_entries = [
        ImportantNode(
            account=node,
            combined_score=round(combined, 4),
            degree=degree,
            risk_score=round(risk, 4)
        )
        for node, combined, degree, risk in important_nodes
    ]

    training_steps = [
        TrainingStep(epoch=s["epoch"], loss=s["loss"], accuracy=s["accuracy"])
        for s in result["training_log"]
    ]

    from sklearn.metrics import confusion_matrix, accuracy_score
    import torch
    import numpy as np

    model = result["model"]
    data = result["data"]
    model.eval()
    import torch.nn.functional as Fn
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        preds = out.argmax(dim=1).numpy()
    true_labels = data.y.numpy()
    acc = accuracy_score(true_labels, preds)
    cm = confusion_matrix(true_labels, preds).tolist()

    return DetectionResult(
        status="success",
        suspicious_accounts=suspicious_accounts,
        total_suspicious=len(suspicious_accounts),
        total_accounts=result["total_accounts"],
        total_transactions=result["total_transactions"],
        accuracy=round(acc, 4),
        confusion_matrix=cm,
        risk_scores=risk_entries,
        important_nodes=important_entries,
        training_log=training_steps,
        threshold=threshold,
        model_info="2-layer GCN (PyTorch Geometric) with Federated Learning (3 clients)"
    )


@app.get("/api/healthz")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
