# CausalTwin SNH '26

**CausalTwin** is a 100% local, real-time Structural Causal Digital Twin for industrial and cloud observability. Instead of alerting on spurious correlations (`CPU 95%` when traffic rises harmlessly), CausalTwin learns directed causal graphs from live telemetry via **DirectLiNGAM**, validates causal pathways with **DoWhy** refutation tests, and prescribes the mathematically minimal `do(X = x)` intervention via **Pearl's counterfactual calculus** and **`scipy.optimize`**.

Zero external or paid API keys are required—everything runs locally in Python and React.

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
Non-Gaussian disturbances (Laplace and Exponential noise) guarantee linear causal identifiability. `DirectLiNGAM` (`measure="kernel"`) with temporal and sink `prior_knowledge` estimates the weighted adjacency matrix $B_0$, prunes edges with $|\beta_{ij}| < 0.12$, and enforces acyclicity in `networkx.DiGraph`.

Each node $v$ is classified into:
- `ROOT_CAUSE`: upstream causal ancestor of `failure_probability` and an actionable control lever.
- `INTERMEDIATE_MEDIATOR`: causal mediator along a directed path to failure.
- `SPURIOUS_CORRELATION`: $|r(v, \text{failure})| > 0.50$ with **zero** directed causal path to failure.
- `TARGET_OUTCOME`: `failure_probability`.

### 2. Pearl Counterfactuals (`do`-Calculus)
Along topological order of the discovered DAG, structural equations $f_v(\text{pa}(v))$ are fit with `Ridge` (and in logit space $g(\text{pa}(Y))$ for bounded `failure_probability`). Given an observed state $x^{\text{obs}}$:
1. **Abduction**: $u_v = x^{\text{obs}}_v - f_v(x^{\text{obs}}_{\text{pa}(v)})$ (or $u_Y = \text{logit}(y^{\text{obs}}) - g(x^{\text{obs}}_{\text{pa}(Y)})$).
2. **Action (`do(X = x)`)**: sever all incoming edges into intervened nodes $X$ and fix $\hat{x}_X = x$.
3. **Prediction**: propagate $\hat{x}_v = f_v(\hat{x}_{\text{pa}(v)}) + u_v$ downstream to compute $\hat{y} = \sigma(g(\hat{x}_{\text{pa}(Y)}) + u_Y)$.

### 3. Minimum Intervention Optimization
To resolve an active fault while minimizing operational change, `scipy.optimize.minimize` (`SLSQP`) solves:
$$\min_{x \in [l, u]} \sum_i \left(\frac{x_i - x^{\text{obs}}_i}{u_i - l_i}\right)^2 \quad \text{s.t.} \quad \text{logit}(p_{\text{target}}) - \hat{\eta}_{\text{cf}}(x) \ge 0$$
where $p_{\text{target}} = 0.15$.

### 4. Empirical Validation (`DoWhy` Refutation)
`DoWhy` identifies the backdoor adjustment set, estimates the linear regression ATE, and validates robustness via:
- `placebo_treatment_refuter` (permuted treatment should collapse effect toward 0, $p > 0.05$).
- `random_common_cause` (adding an unmeasured synthetic confounder should not overturn the estimate, $p > 0.05$).

---

## Empirical Benchmark (50 Trials: `cloud_microservices`)

Measured on `GET /api/benchmark` across 25 decoy-spike trials and 25 root-cause-fault trials:

| Method | False Root-Cause Alarm Rate (Decoy Spikes) | Failure Prevention Success Rate (`< 15%` SLA) |
| :--- | :---: | :---: |
| **Random Forest + Pearson Correlation** | `100.0%` (`25/25`) | `0.0%` (`0/25`) |
| **CausalTwin (`DirectLiNGAM` + `DoWhy` + `scipy`)** | **`0.0%` (`0/25`)** | **`88.0%` (`22/25`)** |

---

## Quick Start

### Option 1: Local Development (Python + Vite)

**Backend (`/backend`)**
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Frontend (`/frontend`)**
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### Option 2: Docker Compose
```bash
docker compose up --build
```
- Frontend UI: `http://localhost:5173`
- Backend API & Docs: `http://localhost:8000/docs`

---

## Testing & Verification
Run all backend unit and integration tests (`simulator`, `causal_engine`, `counterfactual`, and FastAPI/WebSocket `api`):
```powershell
.\backend\venv\Scripts\pytest.exe -v backend\tests
```

Verify frontend production build and lint:
```powershell
npm --prefix frontend run build
npm --prefix frontend run lint
```

---

## API Reference
| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Service status, active domain, mode, and tick counter |
| `GET /api/state` | Live telemetry window, discovered DAG, recommendation, and DoWhy refutation stats |
| `POST /api/switch-domain` | Switch between `cloud_microservices` and `nasa_turbofan` |
| `POST /api/inject-fault` | Trigger `root_cause`, `decoy_spike`, `reset`, or `apply_fix` |
| `POST /api/what-if` | Run real-time `do(X = x)` counterfactual simulation |
| `POST /api/upload-csv` | Upload any time-series CSV for DirectLiNGAM discovery and sensitivity analysis |
| `GET /api/benchmark` | Execute 50-trial RF/Correlation vs. CausalTwin benchmark |
| `WS /ws/telemetry` | 1Hz live telemetry stream with periodic 5-tick DAG recomputation |
