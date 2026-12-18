# QUSEC-DYN & QFE-XGB Quantum Security Workbench

Interactive **React + TypeScript** simulation workbench with a minimal **Flask** backend for the study objectives:

- **Objective 1 (Paper 2 Core):** Exact NumPy state-vector simulation and chi-square validation of **Grover's search** and **Shor's order-finding (QPE + Inverse QFT)** circuits under NISQ depolarising noise.
- **Objective 2 (`intrusion_detection.ipynb` + QUSEC-DYN):** **QRKEP (MDI-QKD)** session setup, **4-qubit quantum risk extraction**, **Actor-Critic Reinforcement Learning (AQDI/ASOE)**, and **QML-IDS** (**VQC**, **QCNN**, **QSVM**) vs. classical ML baselines on `QuSecDyn_QOSL_dataset1.csv` (4,400 events).
- **Objective 3 (QCRI):** Composite **Quantum Cryptanalytic Risk Index** (`QCRI = 0.45·SPTS + 0.35·GAAG_n + 0.20·(1 - F_backend)`) with monotonicity verification, construct validity, and incremental attack discrimination.
- **Objective 4 (QFE-XGB & PMRS):** Stacked hybrid ensemble (`[X_flow || X_QCRI || Z_QML]`), permutation SHAP attribution, McNemar validation, and **PMRS** NIST FIPS 203/204/205 migration planning.

## Local Run (Full Minimal Flask Backend + React TS UI)

1. Install Python dependencies (`numpy`, `pandas`, `scipy`, `scikit-learn`, `flask`, `joblib`):
   ```bash
   pip install -r requirements.txt
   ```
2. Build the React TypeScript frontend (only needed once or after frontend edits):
   ```bash
   cd frontend
   npm install
   npm run build
   cd ..
   ```
3. Start the minimal Flask server (serves both `/api/*` and the built UI):
   ```bash
   python -m backend.app
   ```
   Open `http://127.0.0.1:5050`.

For frontend hot-reload during development:
- Terminal 1: `python -m backend.app`
- Terminal 2: `cd frontend && npm run dev` (opens `http://localhost:5173` proxying `/api` to `127.0.0.1:5050`).

## Vercel Deployment + Live Python Backend (Render)

- **Frontend (Vercel):** Importing this repository directly into **Vercel** uses the root `vercel.json` to install and build `frontend/` into `frontend/dist`.
- **Backend (Render):** Full Python ML dependencies (`numpy`, `scipy`, `scikit-learn`, `pandas`) exceed Vercel's 250 MB serverless bundle limit, so deploy the Flask API as a Web Service on **Render** (using `render.yaml` or manual settings):
  - Build Command: `pip install -r requirements.txt`
  - Start Command: `gunicorn backend.app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 300`
  - Health Check Path: `/api/health`
  - Env Var: `PYTHON_VERSION=3.11.8`
- **Connect Vercel → Render:** In Vercel Project Settings → Environment Variables, set:
  ```
  VITE_API_BASE_URL=https://<your-render-service>.onrender.com/api
  ```
  (Both with and without trailing `/api` are automatically normalized by `frontend/src/api/client.ts`.)
  Then trigger a **Redeploy** on Vercel so the new variable is baked into the Vite bundle.
