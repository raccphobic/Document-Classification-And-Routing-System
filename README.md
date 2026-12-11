# AI Document Classification & Routing System

Classifies a document as Application, Complaint, Contract, Correspondence, Invoice or Request, and recommends a department.

## Run it
```bash
pip install -r requirements.txt -r requirements-dl.txt
export PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"
python -m pytest
streamlit run app/streamlit_app.py
uvicorn docrouter.api:app --app-dir src     # API docs at http://localhost:8000/docs
```

DistilBERT weights are too large for git. Put `model.safetensors` in `models/member5_distilbert/distilbert_handoff/model/`.
Download link: (https://drive.google.com/drive/folders/1kDjN8x4Xa0B7ILIVITFd2cWNj_aTPwsd)

## Experiment tracking
```bash
python -m docrouter.train_baseline --model logreg --out models/baseline.joblib
python -m docrouter.train_baseline --model linearsvc --out models/svc.joblib
python -m docrouter.train_baseline --model nb --out models/nb.joblib
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Deliverables
| Deliverable | Where |
|---|---|
| Dataset | `data/processed/` |
| Text preprocessing pipeline | `notebooks/preprocessing.ipynb`, `src/docrouter/preprocess.py` |
| Baseline model | `notebooks/logisticregression.ipynb`, `src/docrouter/train_baseline.py` |
| Advanced NLP model | `notebooks/distilbert.ipynb`, `notebooks/bilstm.ipynb` |
| Evaluation report | `docs/evaluation_report.md` |
| Error analysis | `docs/error_analysis.md` |
| MLflow tracking | BiLSTM and DistilBERT notebooks, `train_baseline.py` |
| Inference demonstration | `app/streamlit_app.py`, `src/docrouter/api.py` |
| Technical architecture | `docs/architecture.md` |
