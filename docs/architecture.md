# Technical architecture

```mermaid
flowchart LR
  subgraph Training
    R[Raw datasets] --> P[preprocessing.ipynb] --> D[data/processed]
    D --> N[Model notebooks and train_baseline.py]
    N --> T[(MLflow)]
    N --> M[models/]
  end
  subgraph Inference
    U[Text or file] --> S[Streamlit app]
    M --> S
    A[API client] --> F[FastAPI] --> C[clean_text] --> B[baseline.joblib]
    B --> Q[Router]
    F --> L[(predictions.db)]
  end
  Y[configs/routing.yaml] --> Q
  Y --> S
```

- **Streamlit** (`app/streamlit_app.py`) loads the saved models directly and shows the department for the predicted class.
- **FastAPI** (`src/docrouter/api.py`) serves the TF-IDF + Logistic Regression baseline and sends predictions below the threshold to manual review.
- DistilBERT scores best but is not served by the API; it runs in the Streamlit app once its weights are added.
