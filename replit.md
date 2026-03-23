# AML Detection Dashboard

## Overview

A complete Graph-Based Anti-Money Laundering (AML) Detection System using Graph Neural Networks (GNN) and Federated Learning. The system processes multi-bank transaction data, builds a directed graph, trains a 2-layer GCN model with federated learning, and provides risk scoring for suspicious accounts.

## Stack

- **Frontend**: React + Vite + Recharts + TailwindCSS (TypeScript)
- **ML Backend**: Python FastAPI + PyTorch + PyTorch Geometric + NetworkX
- **Monorepo**: pnpm workspaces
- **Node.js version**: 24
- **Python version**: 3.11

## Architecture

```text
artifacts-monorepo/
├── artifacts/
│   ├── aml-dashboard/     # React frontend dashboard (port 21540, path /)
│   ├── ml-backend/        # Python FastAPI + GNN ML service (port 8000, path /ml)
│   └── api-server/        # Express API server (port 8080, path /api)
├── lib/                   # Shared TypeScript libraries
├── attached_assets/       # CSV transaction dataset
└── replit.md
```

## ML Backend (`artifacts/ml-backend/`)

The Python ML service implements the full AML pipeline:

1. **Data Loading**: Reads `multi_bank_aml_dataset_1774248629779.csv` (6329 transactions)
2. **Graph Construction**: NetworkX directed graph (nodes=accounts, edges=transactions)
3. **Feature Engineering**: 9 node features (degree, amounts, frequency - in/out/total)
4. **Label Generation**: Uses CSV labels + anomaly rules for class balance (~12% fraud)
5. **GNN Model**: 2-layer GCN (PyTorch Geometric, in=9, hidden=64, out=2)
6. **Federated Learning**: 3-client simulation with Federated Averaging
7. **Risk Scoring**: Fraud probability (0-1) with adjustable threshold
8. **Explainability**: Top influential nodes by combined degree + GNN score

**Key files:**
- `main.py` - FastAPI app with `/api/detect` and `/api/status` endpoints
- `pipeline.py` - Full ML pipeline (preprocessing → training → scoring)
- `gnn_model.py` - 2-layer GCN architecture
- `federated_learning.py` - Federated averaging across 3 clients

## Frontend Dashboard (`artifacts/aml-dashboard/`)

React dashboard showing:
- Stat cards: suspicious accounts, accuracy, total accounts, threshold
- Adjustable detection threshold slider
- Risk score bar chart (top 20 accounts, color-coded)
- Training progress line chart (loss + accuracy per epoch)
- Risk score table with progress bars
- Important nodes (explainability)
- Confusion matrix
- Suspicious accounts list
- Model information panel

**Key files:**
- `src/pages/Dashboard.tsx` - Main dashboard component
- `src/lib/api.ts` - API client for ML backend

## Workflows

- **`artifacts/aml-dashboard: web`** - React dev server (port 21540)
- **`artifacts/api-server: AML ML Backend`** - Python FastAPI ML service (port 8000, path /ml)
- **`artifacts/api-server: API Server`** - Express API (port 8080, path /api)

## API Endpoints

- `GET /ml/api/status` - Pipeline status (running/ready/error)
- `GET /ml/api/detect?threshold=0.3` - Full detection results
- `GET /ml/api/healthz` - Health check

## Notes

- Model training runs on startup (~30-60 seconds first load)
- The dashboard polls `/ml/api/status` every 3 seconds until ready
- Class-weighted cross-entropy loss handles fraud/normal imbalance
- EvolveGCN can be used as extension for temporal/dynamic graph learning
