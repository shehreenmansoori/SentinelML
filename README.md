# Drift Monitor

## What This Project Demonstrates

- Production ML monitoring pipeline, not a notebook or tutorial.
- Synthetic drift simulation with subtle, gradual shift over 30 batches.
- Dual statistical framework: KS test for continuous features and PSI from scratch.
- Evidently AI HTML reports for industry-standard monitoring output.
- LLM-powered remediation through OpenRouter with structured JSON output.
- MLflow experiment tracking with one run per production batch.
- Streamlit dark-theme Mission Control dashboard with batch playback.
- Pure unit test suite with no file I/O, MLflow calls, or network calls.
- Companion feature space to churn-predictor, but fully independent code.

## Project Structure

```text
drift-monitor/
|-- data/
|   |-- reference/reference_data.csv
|   `-- batches/batch_001.csv through batch_030.csv
|-- reports/
|   |-- evidently/
|   |-- drift_log.json
|   `-- llm_remediation.json
|-- models/drift_thresholds.json
|-- logs/
|-- mlruns/
|-- src/
|   |-- simulate_data.py
|   |-- drift_detector.py
|   |-- evidently_reporter.py
|   |-- llm_explainer.py
|   `-- pipeline.py
|-- app/streamlit_app.py
|-- tests/
|-- scripts/
|-- .streamlit/config.toml
|-- init_project.py
|-- run_app.ps1
|-- requirements.txt
|-- .env.example
`-- README.md
```

## Quick Start

1. `python -m venv .venv && .venv\Scripts\activate`
2. `pip install -r requirements.txt`
3. `cp .env.example .env` then add your OpenRouter API key from https://openrouter.ai/keys
4. `python init_project.py`
5. `python -m src.pipeline`
6. `python scripts/check_artifacts.py`
7. `.\run_app.ps1`
8. `pytest`

To skip the LLM step with no key: `python -m src.pipeline --skip-llm`

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| OPENROUTER_API_KEY | Yes for LLM | none | From https://openrouter.ai/keys |
| OPENROUTER_MODEL | No | z-ai/glm-4.5-air:free | OpenRouter model string |
| OPENROUTER_BASE_URL | No | https://openrouter.ai/api/v1 | OpenRouter API base URL |

## Drift Statistics

| Test | Features | Threshold | Interpretation |
|---|---|---|---|
| KS Test | Continuous features | p < 0.05 | Rejects same-distribution null hypothesis |
| PSI | Categorical and ordinal features | 0.10 warn / 0.20 alert | Population Stability Index |

Continuous features are `credit_score`, `age`, `balance`, and `estimated_salary`.
PSI features are the remaining categorical, ordinal, and binary fields.

## Drift Schedule

Drift is injected gradually starting at batch 10 across five features.

| Feature | Start Batch | End Batch | Total Shift |
|---|---:|---:|---|
| credit_score | 10 | 30 | -31.5 mean shift |
| age | 10 | 30 | +8.4 mean shift |
| balance | 15 | 30 | -12,800 mean shift |
| active_member | 20 | 30 | -0.088 probability shift |
| country_Germany | 18 | 30 | +0.065 probability shift |

## Tech Stack

- Monitoring: SciPy KS test, custom PSI, Evidently AI.
- LLM: OpenRouter through the OpenAI Python client.
- Tracking: MLflow local experiment runs.
- Frontend: Streamlit and Plotly.
- Dev Tools: pytest, tabulate, python-dotenv.

## Architecture Diagram

```text
REFERENCE DATA (2000 rows)
         |
simulate_data.py -> 30 production batches (200 rows each)
         |
drift_detector.py
  |-- KS test (scipy)     -> p-value per continuous feature
  `-- PSI (from scratch) -> stability score per categorical feature
         |               \
   MLflow runs         evidently_reporter.py -> HTML reports
         |
  drift_log.json
         |
  llm_explainer.py -> OpenRouter API -> structured remediation plan
         |
  app/streamlit_app.py (Mission Control dashboard)
```

## Interview Questions Answered in Code

1. Why KS test over PSI for continuous features?
   See `src/drift_detector.py` for the module-level rationale.

2. How is drift simulated realistically?
   See `src/simulate_data.py` and `DRIFT_SCHEDULE`.

3. What if the LLM hallucinates?
   See `src/llm_explainer.py` for strict JSON parsing, retries, and fallback output.

4. How would you deploy this as a live monitoring system?
   Replace `simulate_data.py` with a database reader and schedule
   `pipeline.run_pipeline(skip_simulation=True)`.
