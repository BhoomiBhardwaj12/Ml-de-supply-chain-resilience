# ML-DE Supply Chain Dashboard

This Streamlit app demonstrates the research paper **"ML-DE for Resilient Supply Chain Disruption Handling"** using a synthetic dataset and an interactive optimization workflow.

## What the app shows

- Disruption risk prediction using benchmark machine learning models
- Differential Evolution based contingency optimization
- Interactive scenario controls for demand, supplier, routing, and geopolitical risk
- Benchmark comparison using the paper's reported results
- Synthetic dataset explorer for demonstration and classroom use

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Included files

- `app.py` - Streamlit dashboard
- `requirements.txt` - Python dependencies
- `sample_supply_chain_data.csv` - synthetic demo dataset
- `logo.jpg` - university logo used for branding

## Notes

The application is a **demonstrator**, not a production ERP integration. It is designed to communicate the logic of the research paper in a clean and interactive form.
