# CausalTwin — SNH '26 Hackathon

> **Structural Causal Digital Twin for Root-Cause Isolation, Empirical Refutation, and Counterfactual Self-Healing**  
> Built for **SNH '26** · 100% local execution with zero paid external APIs.

**CausalTwin** replaces fragile correlation-based alerting with real causal reasoning. Instead of paging operators on spurious correlations (such as a non-causal `CPU` or `vibration` spike when benign load increases), CausalTwin discovers directed acyclic causal graphs (**DirectLiNGAM**), validates pathways with empirical refutation (**DoWhy**), evaluates live `do(X = x)` counterfactuals (**Pearl's Abduction–Action–Prediction calculus**), and computes the mathematically minimal fix (`scipy.optimize.minimize`).

---

## Live Deployment

- **Live Dashboard (Vercel):** https://causal-twin-snh-26.vercel.app/
- **Backend API Health (Render):** https://causaltwin-backend-g5hm.onrender.com/health
- **API Docs (Swagger UI):** https://causaltwin-backend-g5hm.onrender.com/docs

*(Note: Because the backend runs on Render's free tier, the initial request after idle sleep may take ~30–60s to wake the container.)*

---

## Core Capabilities

- **Dual Industrial Digital Twins:** Switch seamlessly between **Cloud Microservices** (`cache_hit_rate` → `db_lock_wait_ms` → `api_latency_ms` → `failure_probability`, with spurious `cpu_utilization`) and **NASA Turbofan Engine** (`coolant_flow` → `core_temp` → `compressor_pressure` → `exhaust_temp` → `failure_probability`, with spurious `vibration_decoy`).
- **Chaos & Fault Injection:** Trigger a true upstream `Root-Cause Fault`, a non-causal `Correlated Decoy` spike, `Apply Fix`, or `Reset`, plus a 3-step **Guided Walkthrough** illustrating why decoy alerts are suppressed while root causes are remediated.
- **Interactive Causal DAG Canvas:** Visualizes directed causal pathways (`ReactFlow` + `Dagre`), edge weights (`|β| >= 0.12`), and node roles (`ROOT_CAUSE`, `INTERMEDIATE_MEDIATOR`, `SPURIOUS_CORRELATION`, `TARGET_OUTCOME`).
- **Real-Time `do(X = x)` What-If Simulator:** Adjust operational sliders to simulate downstream counterfactual cascading impacts before intervening.
- **Custom CSV Causal Discovery:** Upload any numeric time-series CSV (`>= 20` rows, `>= 3` columns) to discover its DAG, run DoWhy refutations, and compute `+25%` counterfactual sensitivity rankings.
- **Live 50-Trial Empirical Benchmark:** Compare **Random Forest + Pearson Correlation** against **CausalTwin** live across 25 decoy-spike and 25 root-cause-fault trials.

---

## System Architecture

```mermaid
flowchart LR
    SIM["Structural Simulator / Custom CSV<br/>(Cloud Microservices & NASA Turbofan)"] -->|"1Hz Sliding Window (250 rows)"| DISC["CausalDiscoveryEngine<br/>(VAR Lag-1 + DirectLiNGAM + NetworkX)"]
    DISC -->|"Pruned Acyclic DAG (|β| >= 0.12)"| CF["CounterfactualEngine<br/>(Pearl Abduction-Action-Prediction)"]
    DISC -->|"GML / DOT Causal Graph"| DOWHY["DoWhy CausalModel<br/>(Placebo & Random Common Cause Refuters)"]
    CF -->|"SLSQP Logit-Space Constraint"| OPT["Minimum Intervention Optimizer<br/>(scipy.optimize.minimize)"]
    DISC --> API["FastAPI + WebSocket Stream<br/>(/api/state, /api/what-if, /ws/telemetry)"]
    CF --> API
    DOWHY --> API
    OPT --> API
    API -->|"1Hz Live JSON + REST"| UI["React + Tailwind Dashboard<br/>(ReactFlow + Dagre + Recharts)"]
```

---

## Mathematical Formulation

### 1. Time-Series Causal Discovery (VAR-LiNGAM)
Given a sliding telemetry window $X \in \mathbb{R}^{T \times k}$ ($T = 250$), `CausalDiscoveryEngine` conditions out lag-1 temporal dynamics via Ridge regression:
$$E_t = \tilde{X}_t - \tilde{X}_{t-1} B_1^\top$$
Non-Gaussian disturbances (Laplace and Exponential noise) guarantee linear causal identifiability. `DirectLiNGAM` (`measure="kernel"`) with sink `prior_knowledge` estimates the weighted adjacency matrix $B_0$, prunes edges with $|\beta_{ij}| < 0.12$, and enforces acyclicity in `networkx.DiGraph`.

Each node $v$ is classified into:
- `ROOT_CAUSE`: upstream causal ancestor of `failure_probability` and an actionable control lever.
- `INTERMEDIATE_MEDIATOR`: causal mediator along a directed path to failure.
- `SPURIOUS_CORRELATION`: $|r(v, \text{failure})| > 0.50$ with **zero** directed causal path to failure.
- `TARGET_OUTCOME`: target failure variable (`failure_probability`).

### 2. Pearl Counterfactuals (`do`-Calculus)
Along topological order of the discovered DAG, structural equations $f_v(\text{pa}(v))$ are fit with `Ridge` (and in logit space $g(\text{pa}(Y))$ for bounded `failure_probability`). Given an observed state $x^{\text{obs}}$:
1. **Abduction**: $u_v = x^{\text{obs}}_v - f_v(x^{\text{obs}}_{\text{pa}(v)})$ (or $u_Y = \text{logit}(y^{\text{obs}}) - g(x^{\text{obs}}_{\text{pa}(Y)})$).
2. **Action (`do(X = x)`)**: sever all incoming edges into intervened nodes $X$ and fix $\hat{x}_X = x$.
3. **Prediction**: propagate $\hat{x}_v = f_v(\hat{x}_{\text{pa}(v)}) + u_v$ downstream to compute $\hat{y} = \sigma(g(\hat{x}_{\text{pa}(Y)}) + u_Y)$.

### 3. Minimum Intervention Optimization
To resolve an active fault while minimizing operational change, `scipy.optimize.minimize` (`SLSQP`) solves:
$$\min_{x \in [l, u]} \sum_i \left(\frac{x_i - x^{\text{obs}}_i}{u_i - l_i}\right)^2 \quad \text{s.t.} \quad \text{logit}(p_{\text{target}}) - \hat{\eta}_{\text{cf}}(x) \ge 0$$
where $p_{\text{target}} = 0.15$ (with a $0.08$ margin during active-fault benchmark prevention).

### 4. Empirical Validation (`DoWhy` Refutation)
`DoWhy` identifies the backdoor adjustment set, estimates the linear regression ATE, and validates robustness via:
- `placebo_treatment_refuter` (permuted treatment should collapse effect toward 0, $p > 0.05$).
- `random_common_cause` (adding an unmeasured synthetic confounder should not overturn the estimate, $p > 0.05$).

---

## Empirical Benchmark (50 Trials)

Measured live via `GET /api/benchmark` across 25 decoy-spike trials and 25 active root-cause-fault trials:

| Domain | Method | False Root-Cause Alarm Rate (Decoys) | Failure Prevention Rate (`< 15%` SLA) |
| :--- | :--- | :---: | :---: |
| `cloud_microservices` | Random Forest + Pearson Correlation | `100.0%` (`25/25`) | `0.0%` (`0/25`) |
| `cloud_microservices` | **CausalTwin (`DirectLiNGAM` + `DoWhy` + `scipy`)** | **`0.0%` (`0/25`)** | **`88.0%` (`22/25`)** |
| `nasa_turbofan` | Random Forest + Pearson Correlation | `96.0%` (`24/25`) | `0.0%` (`0/25`) |
| `nasa_turbofan` | **CausalTwin (`DirectLiNGAM` + `DoWhy` + `scipy`)** | **`0.0%` (`0/25`)** | **`60.0%` (`15/25`)** |

---

## Tech Stack & Project Structure

- **Backend:** Python 3.11, FastAPI, Uvicorn, WebSockets, `causal-learn` (`DirectLiNGAM`), `DoWhy`, `SciPy` (`SLSQP`), `scikit-learn` (`Ridge`, `RandomForestRegressor`), `NetworkX`, `NumPy`, `Pandas`
- **Frontend:** React, Vite, Tailwind CSS, `@xyflow/react` + `@dagrejs/dagre`, `Recharts`, `Lucide React`
- **Containerization:** Docker + Nginx + Docker Compose

```text
causaltwin-snh26/
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI API, TwinRuntime caching, WebSocket loop, benchmark
│   │   ├── causal_engine.py    # VAR-LiNGAM lag-1 residualization + DirectLiNGAM + DAG builder
│   │   ├── counterfactual.py   # Pearl Abduction-Action-Prediction, SLSQP optimizer, DoWhy refuter
│   │   └── simulator.py        # Non-Gaussian Cloud Microservices & NASA Turbofan simulators
│   ├── data/                   # Baseline sample telemetry CSV datasets
│   ├── tests/                  # Pytest unit and integration test suite
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.js       # REST + WebSocket client
│   │   ├── components/         # CausalGraphCanvas, WhatIfSimulator, BenchmarkModal, etc.
│   │   └── App.jsx             # Dashboard layout & state management
│   └── Dockerfile
└── docker-compose.yml
```

---

## Quick Start

### Option 1: Docker Compose (Recommended)
```bash
docker compose up --build -d
```
*(If building on Windows inside a OneDrive-synced folder where BuildKit encounters file reparse points on the frontend context, build the frontend with `DOCKER_BUILDKIT=0` / `COMPOSE_DOCKER_CLI_BUILD=0`.)*

- **Frontend Dashboard:** `http://localhost:5173`
- **Backend API & Swagger Docs:** `http://localhost:8000/docs`

### Option 2: Local Development (Python + Vite)

**Backend (`backend/`)**
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Frontend (`frontend/`)**
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### Option 3: Render Cloud Deployment (Backend)
Deploy directly using the included [render.yaml](render.yaml) Blueprint (Docker runtime, health check `/health`, dynamic `$PORT`), or configure a **Python Web Service** with:
- **Root Directory:** `backend` (uses `.python-version` `3.11.9`)
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

---

## Testing & Verification

Run the backend test suite (`simulator`, `causal_engine`, `counterfactual`, and FastAPI/WebSocket `api`):
```powershell
.\backend\venv\Scripts\pytest.exe -v backend\tests
```

Verify the frontend production build and linter:
```powershell
npm --prefix frontend run build
npm --prefix frontend run lint
```

---

## API Reference

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Service health status, active domain, mode, and tick counter |
| `GET /api/state` | Telemetry history window, discovered DAG, recommendation, and DoWhy refutation stats |
| `POST /api/switch-domain` | Switch between `cloud_microservices` and `nasa_turbofan` |
| `POST /api/inject-fault` | Trigger `root_cause`, `decoy_spike`, `reset`, or `apply_fix` |
| `POST /api/what-if` | Run real-time `do(X = x)` counterfactual simulation |
| `POST /api/upload-csv` | Upload a numeric time-series CSV for DirectLiNGAM discovery and counterfactual sensitivity |
| `GET /api/benchmark` | Execute the 50-trial RF/Correlation vs. CausalTwin benchmark |
| `WS /ws/telemetry` | 1Hz live telemetry stream with non-blocking background DAG updates during active faults |
