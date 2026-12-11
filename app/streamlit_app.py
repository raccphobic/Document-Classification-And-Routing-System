"""
Document Classifier – Model Gallery
Streamlit app that displays the models trained in the four team notebooks.

Run with:  streamlit run app.py

All numbers below were copied from the saved cell outputs of the notebooks.
Optional "Try it" tab: put your saved files in ./outputs/ (see bottom of file).
"""
from pathlib import Path

import altair as alt
import pandas as pd
import sys

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docrouter.routing import Router

st.set_page_config(page_title="Document Classifier Models", page_icon="📄", layout="wide")

ROUTER = Router.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "routing.yaml")

CLASSES = ["Application", "Complaint", "Contract", "Correspondence", "Invoice", "Request"]

# ----------------------------------------------------------------------------
# Data copied from the notebooks (validation split, 1,761 documents)
# ----------------------------------------------------------------------------
MODELS = {
    "TF-IDF + Linear SVM": {
        "family": "Linear", "owner": "Member 2",
        "setup": "TF-IDF (1-2 grams, min_df=5, 37,098 features) + LinearSVC (C=1.0)",
        "accuracy": 0.9847, "macro_f1": 0.9848, "weighted_f1": 0.9847, "errors": 27,
        "train_seconds": 0.4, "proba": False,
        "report": {  # precision, recall, f1, support
            "Application": (0.9931, 0.9863, 0.9897, 292), "Complaint": (1.0, 1.0, 1.0, 295),
            "Contract": (0.9964, 0.9894, 0.9929, 283), "Correspondence": (0.9758, 0.9463, 0.9608, 298),
            "Invoice": (0.9450, 0.9865, 0.9653, 296), "Request": (1.0, 1.0, 1.0, 297)},
    },
    "TF-IDF + Logistic Regression": {
        "family": "Linear", "owner": "Member 2",
        "setup": "TF-IDF (1-2 grams, min_df=5) + LogisticRegression (C=1.0, lbfgs)",
        "accuracy": 0.9796, "macro_f1": 0.9797, "weighted_f1": 0.9796, "errors": 36,
        "train_seconds": 4.6, "proba": True,
        "report": {
            "Application": (0.9930, 0.9692, 0.9809, 292), "Complaint": (0.9933, 1.0, 0.9966, 295),
            "Contract": (0.9964, 0.9823, 0.9893, 283), "Correspondence": (0.9590, 0.9430, 0.9509, 298),
            "Invoice": (0.9387, 0.9831, 0.9604, 296), "Request": (1.0, 1.0, 1.0, 297)},
    },
    "TF-IDF + Naive Bayes": {
        "family": "Linear", "owner": "Member 2",
        "setup": "TF-IDF (1-2 grams, min_df=5) + MultinomialNB (alpha=1.0)",
        "accuracy": 0.9767, "macro_f1": 0.9768, "weighted_f1": 0.9767, "errors": 41,
        "train_seconds": 0.0, "proba": True,
        "report": {
            "Application": (0.9930, 0.9726, 0.9827, 292), "Complaint": (0.9866, 1.0, 0.9933, 295),
            "Contract": (0.9929, 0.9823, 0.9876, 283), "Correspondence": (0.9550, 0.9262, 0.9404, 298),
            "Invoice": (0.9355, 0.9797, 0.9571, 296), "Request": (1.0, 1.0, 1.0, 297)},
    },
    "DistilBERT": {
        "family": "Transformer", "owner": "Member 5",
        "setup": "distilbert-base-uncased fine-tuned on text_light (max length 384, lr 5e-5, best epoch 4), "
                 "temperature-scaled probabilities (T=1.44)",
        "accuracy": 0.9869, "macro_f1": 0.9870, "weighted_f1": 0.9869, "errors": 23,
        "train_seconds": 378.0, "proba": True,
        "report": {
            "Application": (0.9966, 0.9966, 0.9966, 292), "Complaint": (1.0, 1.0, 1.0, 295),
            "Contract": (0.9965, 0.9929, 0.9947, 283), "Correspondence": (0.9695, 0.9597, 0.9646, 298),
            "Invoice": (0.9600, 0.9730, 0.9664, 296), "Request": (1.0, 1.0, 1.0, 297)},
    },
    "BiLSTM + GloVe": {
        "family": "Deep learning", "owner": "Member 4",
        "setup": "BiLSTM (64 units), frozen GloVe embeddings, sequence length 192, tracked with MLflow",
        "accuracy": 0.9744, "macro_f1": 0.9747, "weighted_f1": 0.9745, "errors": 45,
        "macro_precision": 0.9749, "macro_recall": 0.9746,
        "train_seconds": 53.0, "proba": True,
        "report": None,
    },
    "TF-IDF + Logistic Regression (baseline)": {
        "family": "Linear", "owner": "Member 2",
        "setup": "TF-IDF (unigrams, min_df=2, 32,951 features) + LogisticRegression (C=1.0)",
        "accuracy": 0.9761, "macro_f1": 0.9764, "weighted_f1": 0.9762, "errors": None,
        "train_seconds": 4.1, "proba": True,
        "report": {
            "Application": (0.9930, 0.9692, 0.9809, 292), "Complaint": (0.9966, 0.9966, 0.9966, 295),
            "Contract": (0.9964, 0.9823, 0.9893, 283), "Correspondence": (0.9517, 0.9262, 0.9388, 298),
            "Invoice": (0.9238, 0.9831, 0.9525, 296), "Request": (1.0, 1.0, 1.0, 297)},
    },
    "TF-IDF + Random Forest": {
        "family": "Ensemble", "owner": "Member 3",
        "setup": "TF-IDF + chi-square feature selection (k=5000) + RandomForest (200 trees, max_features=log2)",
        "accuracy": 0.9682, "macro_f1": 0.9686, "weighted_f1": 0.9684, "errors": 56,
        "train_seconds": None, "proba": True,
        "report": {
            "Application": (0.9964, 0.9521, 0.9737, 292), "Complaint": (0.9866, 0.9966, 0.9916, 295),
            "Contract": (0.9964, 0.9717, 0.9839, 283), "Correspondence": (0.9109, 0.9262, 0.9185, 298),
            "Invoice": (0.9253, 0.9628, 0.9437, 296), "Request": (1.0, 1.0, 1.0, 297)},
    },
    "TF-IDF + XGBoost": {
        "family": "Ensemble", "owner": "Member 3",
        "setup": "TF-IDF + chi-square feature selection (k=5000) + XGBoost (150 trees, max_depth=4, "
                 "learning_rate=0.2, multi:softprob); 8-candidate randomized search x 3-fold CV",
        "accuracy": 0.9744, "macro_f1": 0.9746, "weighted_f1": 0.9745, "errors": 45,
        "train_seconds": None, "proba": True,
        "report": {
            "Application": (0.9861, 0.9726, 0.9793, 292), "Complaint": (0.9899, 0.9966, 0.9932, 295),
            "Contract": (0.9964, 0.9753, 0.9857, 283), "Correspondence": (0.9398, 0.9430, 0.9414, 298),
            "Invoice": (0.9498, 0.9595, 0.9546, 296), "Request": (0.9867, 1.0, 0.9933, 297)},
    },
}

# Member 3 test results (scored once, after selection on validation)
ENSEMBLE_TEST = {"TF-IDF + Random Forest": {"accuracy": 0.9756, "macro_f1": 0.9757, "errors": 43},
                 "TF-IDF + XGBoost": {"accuracy": 0.9722, "macro_f1": 0.9723, "errors": 49}}

# BiLSTM test results (Member 4 notebook, run BiLSTM_64_GloVe_192, test split evaluated once)
BILSTM_TEST = {"accuracy": 0.9779, "macro_precision": 0.9782, "macro_recall": 0.9779,
               "macro_f1": 0.9780, "weighted_f1": 0.9779}
BILSTM_TEST_REPORT = {
    "Application": (0.9965, 0.9760, 0.9862, 292), "Complaint": (0.9966, 0.9866, 0.9916, 298),
    "Contract": (0.9830, 0.9966, 0.9897, 290), "Correspondence": (0.9279, 0.9626, 0.9449, 294),
    "Invoice": (0.9655, 0.9459, 0.9556, 296), "Request": (1.0, 1.0, 1.0, 291)}
BILSTM_TEST_CM = [  # rows = actual, columns = predicted
    [285, 0, 0, 7, 0, 0], [0, 294, 4, 0, 0, 0], [0, 0, 289, 0, 1, 0],
    [0, 1, 1, 283, 9, 0], [1, 0, 0, 15, 280, 0], [0, 0, 0, 0, 0, 291]]

BILSTM_EXPERIMENTS = pd.DataFrame([
    ("BiLSTM_64_GloVe_192", 192, 64, False, 3665506, 0.9744, 0.9747, 53.0),
    ("BiLSTM_64_GloVe_128", 128, 64, False, 3665506, 0.9727, 0.9729, 42.6),
    ("BiLSTM_128_GloVe_320", 320, 128, False, 3819618, 0.9722, 0.9725, 62.3),
    ("BiLSTM_64_GloVeFT_320", 320, 64, True, 3665506, 0.9676, 0.9681, 35.5),
    ("BiLSTM_64_GloVe_256", 256, 64, False, 3665506, 0.9676, 0.9679, 43.5),
    ("BiLSTM_64_GloVe_320", 320, 64, False, 3665506, 0.9631, 0.9635, 35.8),
], columns=["experiment", "seq_len", "lstm_units", "embedding_trainable", "parameters",
            "val_accuracy", "val_macro_f1", "train_seconds"])

TFIDF_EXPERIMENTS = pd.DataFrame([
    ("(1, 2)", 5, 37098, 0.9796, 0.9797, 7.2), ("(1, 1)", 5, 12707, 0.9779, 0.9780, 3.5),
    ("(1, 2)", 2, 120080, 0.9767, 0.9769, 14.3), ("(1, 1)", 2, 32951, 0.9761, 0.9764, 4.2),
], columns=["ngram_range", "min_df", "n_features", "val_accuracy", "val_macro_f1", "train_seconds"])

ROUTING_TEST = pd.DataFrame({
    "threshold": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
    "automation_rate": [0.9972, 0.9938, 0.9892, 0.9864, 0.9818, 0.9790, 0.9688, 0.9654, 0.9568, 0.9364],
    "routing_accuracy": [0.9789, 0.9811, 0.9834, 0.9845, 0.9855, 0.9867, 0.9900, 0.9906, 0.9911, 0.9951],
})

SOURCE_ACCURACY = pd.DataFrame({
    "source": ["CFPB", "CUAD", "RVL", "Bitext"], "n": [298, 290, 809, 364],
    "accuracy": [0.9866, 0.9966, 0.9580, 1.0],
})

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def macro_pr(m: dict):
    """Macro precision and recall: stored values if given, else the mean of the per-class report."""
    if m.get("macro_precision") is not None:
        return m["macro_precision"], m["macro_recall"]
    rep = m["report"]
    return (round(sum(v[0] for v in rep.values()) / len(rep), 4),
            round(sum(v[1] for v in rep.values()) / len(rep), 4))


def leaderboard() -> pd.DataFrame:
    rows = []
    for name, m in MODELS.items():
        prec, rec = macro_pr(m)
        rows.append({"Model": name, "Family": m["family"], "Owner": m["owner"],
                     "Accuracy": m["accuracy"], "Macro precision": prec, "Macro recall": rec,
                     "Macro F1": m["macro_f1"],
                     "Errors (of 1,761)": m["errors"], "Train time (s)": m["train_seconds"],
                     "Probabilities": "Yes" if m["proba"] else "No"})
    return pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)


def report_df(report: dict) -> pd.DataFrame:
    return pd.DataFrame(report, index=["Precision", "Recall", "F1", "Support"]).T


def heatmap(cm, labels, title):
    df = pd.DataFrame(cm, index=labels, columns=labels).reset_index().melt(
        id_vars="index", var_name="Predicted", value_name="Count").rename(columns={"index": "Actual"})
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=labels, axis=alt.Axis(labelAngle=-30)),
        y=alt.Y("Actual:N", sort=labels))
    rect = base.mark_rect().encode(color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None))
    text = base.mark_text(fontSize=13).encode(
        text="Count:Q",
        color=alt.condition(alt.datum.Count > 150, alt.value("white"), alt.value("black")))
    return (rect + text).properties(height=380, title=title)


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------
st.title("Document Classifier: Model Gallery")
st.caption("Six document types (Application, Complaint, Contract, Correspondence, Invoice, Request) · "
           "11,706 documents · 8,184 train / 1,761 validation / 1,761 test")

tab_overview, tab_detail, tab_try = st.tabs(
    ["Model Leaderboard", "Model details", "Test The Models"])

# ---------------- Overview ----------------
with tab_overview:
    lb = leaderboard()
    best = lb.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Models", len(lb))
    c2.metric("Best model", best["Model"])
    c3.metric("Best macro F1", f"{best['Macro F1']:.4f}")
    c4.metric("Best accuracy", f"{best['Accuracy']:.4f}")

    families = st.multiselect("Filter by family", sorted(lb["Family"].unique()),
                              default=sorted(lb["Family"].unique()))
    view = lb[lb["Family"].isin(families)]

    st.subheader("Validation leaderboard")
    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "Accuracy": st.column_config.ProgressColumn(format="%.4f", min_value=0.95, max_value=1.0),
            "Macro precision": st.column_config.ProgressColumn(format="%.4f", min_value=0.95, max_value=1.0),
            "Macro recall": st.column_config.ProgressColumn(format="%.4f", min_value=0.95, max_value=1.0),
            "Macro F1": st.column_config.ProgressColumn(format="%.4f", min_value=0.95, max_value=1.0),
            "Train time (s)": st.column_config.NumberColumn(format="%.1f"),
        })

    chart = alt.Chart(view).mark_bar().encode(
        x=alt.X("Macro F1:Q", scale=alt.Scale(domain=[0.95, 0.99])),
        y=alt.Y("Model:N", sort="-x"),
        color=alt.Color("Family:N"),
        tooltip=["Model", "Family", "Accuracy", "Macro precision", "Macro recall", "Macro F1"],
    ).properties(height=280)
    st.altair_chart(chart, width="stretch")

    st.info(
        "All models score within about 1.8 points of each other on validation. DistilBERT is first "
        "(0.9870 macro F1) but only about 0.2 points ahead of the Linear SVM (0.9848), which is within the "
        "~0.5-point noise Member 5's notebook notes for a single training run. The SVM trains in under a "
        "second and is a few MB; DistilBERT is about 255 MB and took ~277 ms per document on CPU. "
        "The BiLSTM (0.9747) and XGBoost (0.9746) trail the TF-IDF linear models. Scored once on the test set: "
        "DistilBERT 0.9847, BiLSTM 0.9780, Random Forest 0.9757 and XGBoost 0.9723.")

# ---------------- Model details ----------------
with tab_detail:
    name = st.selectbox("Choose a model", list(MODELS))
    m = MODELS[name]
    st.markdown(f"**{m['family']}** model · built by **{m['owner']}**")
    st.write(m["setup"])

    cols = st.columns(4)
    cols[0].metric("Accuracy", f"{m['accuracy']:.4f}")
    cols[1].metric("Macro F1", f"{m['macro_f1']:.4f}")
    cols[2].metric("Errors", m["errors"] if m["errors"] is not None else "n/a")
    cols[3].metric("Train time", f"{m['train_seconds']:.1f}s" if m["train_seconds"] is not None else "n/a")
    if name in ENSEMBLE_TEST:
        t = ENSEMBLE_TEST[name]
        st.caption(f"Test set (scored once): accuracy {t['accuracy']:.4f} · macro F1 {t['macro_f1']:.4f} · "
                   f"{t['errors']} errors of 1,761")

    # BiLSTM has no saved per-class validation report, so show its test report instead
    use_test = m["report"] is None and name == "BiLSTM + GloVe"
    report = BILSTM_TEST_REPORT if use_test else m["report"]
    if report:
        st.subheader(f"Per-class {'test' if use_test else 'validation'} report")
        if use_test:
            st.caption("These per-class results are from the test set. The metrics above are from validation.")
        rep = report_df(report)
        st.dataframe(rep.style.format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}", "Support": "{:.0f}"}),
                     width="stretch")
        f1 = rep["F1"].reset_index().rename(columns={"index": "Class"})
        st.altair_chart(
            alt.Chart(f1).mark_bar(clip=True).encode(
                x=alt.X("Class:N", sort=CLASSES), y=alt.Y("F1:Q", scale=alt.Scale(domain=[0.9, 1.0])),
                tooltip=["Class", "F1"]).properties(height=260),
            width="stretch")
        weakest = rep["F1"].idxmin()
        st.caption(f"Weakest class: **{weakest}** (F1 {rep['F1'].min():.4f}). "
                   "Correspondence and Invoice are the most commonly confused classes across models.")
    if use_test:
        st.altair_chart(heatmap(BILSTM_TEST_CM, CLASSES, "Confusion matrix (test set)"), width="stretch")

# ---------------- Try it ----------------
import html as _html
import json
import re
import unicodedata

SAMPLES = {
    "Invoice": "INVOICE No. 1042  Date: 12 March 2024. Total amount due: $350.00. Payment terms: net 30 days. Please remit to Accounts Receivable.",
    "Complaint": "I am writing to file a complaint about unauthorized charges on my account. The company has not responded to my dispute.",
    "Contract": "This Agreement is entered into by and between the parties and shall be governed by the laws of the State. Termination. Indemnification.",
    "Request": "Please send me the requested documents at your earliest convenience. I would like to request an update on my file.",
}


def strip_noise(raw: str) -> str:
    """Member 1's light cleaning (= the `text_light` column). DistilBERT was trained on this."""
    t = _html.unescape(raw)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"(https?://|www\.)\S+", " ", t)
    t = re.sub(r"#{2,}", " ", t)
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"[\x00-\x1f\x7f]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_text(raw: str) -> str:
    """Member 1's full cleaning (= the `text_clean` column): lowercase, numbers -> 0."""
    return re.sub(r"\d+", "0", strip_noise(raw).lower())


def extract_text(uploaded) -> str:
    """Pull plain text out of an uploaded txt / pdf / docx / image file."""
    import io
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if name.endswith((".txt", ".md", ".csv")):
        return data.decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(io.BytesIO(data)).pages)
    if name.endswith(".docx"):
        import docx
        return "\n".join(par.text for par in docx.Document(io.BytesIO(data)).paragraphs)
    if name.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
        from PIL import Image
        import pytesseract
        return pytesseract.image_to_string(Image.open(io.BytesIO(data)))
    raise ValueError("Unsupported file type")


@st.cache_resource
def load_joblib(path: str):
    import joblib
    return joblib.load(path)


def n_features_of(obj):
    if hasattr(obj, "vocabulary_"):
        return len(obj.vocabulary_)
    return getattr(obj, "n_features_in_", None)


def find_vectorizer(model, vec_files):
    """Pick the saved TF-IDF vectorizer whose feature count matches the model."""
    want = n_features_of(model)
    for vf in vec_files:
        vec = load_joblib(str(vf))
        if want is None or n_features_of(vec) == want:
            return vec
    return None


def predict_sklearn(path, vec_files, clean):
    import numpy as np
    model = load_joblib(str(path))
    clf = getattr(model, "named_steps", {}).get("clf")
    if clf is not None and type(clf).__name__ == "XGBClassifier":
        clf.set_params(device="cpu", n_jobs=1)          # trained on a Colab GPU; run it on CPU here
    if hasattr(model, "named_steps"):                 # Member 3 pipelines take raw text_clean
        X = [clean]
    else:
        vec = find_vectorizer(model, vec_files)
        if vec is None:
            raise ValueError("no saved vectorizer matches this model's feature count")
        X = vec.transform([clean])
    pred = int(model.predict(X)[0])
    probs, note = None, ""
    if hasattr(model, "predict_proba"):
        probs = pd.Series(model.predict_proba(X)[0], index=CLASSES)
    elif hasattr(model, "decision_function"):          # LinearSVC: scores, not probabilities
        sc = np.ravel(model.decision_function(X))
        probs = pd.Series(np.exp(sc) / np.exp(sc).sum(), index=CLASSES)
        note = "SVM has no true probabilities; bars show a softmax of its decision scores."
    return CLASSES[pred], probs, note


@st.cache_resource
def load_distilbert(root: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    r = Path(root)
    cfg = json.loads((r / "routing_config.json").read_text(encoding="utf-8"))
    labels = json.loads((r / "label_mapping.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in labels["id2label"].items()}
    tok = AutoTokenizer.from_pretrained(r / "tokenizer")
    model = AutoModelForSequenceClassification.from_pretrained(r / "model").eval()
    return model, tok, id2label, cfg


def predict_distilbert(root, raw_text):
    """Same steps as the bundle's inference.py, without importing its preprocess.py."""
    import torch
    import torch.nn.functional as F
    model, tok, id2label, cfg = load_distilbert(str(root))
    enc = tok(strip_noise(raw_text), truncation=True, max_length=int(cfg["max_length"]), return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits.float()
    p = F.softmax(logits / float(cfg["temperature"]), dim=-1)[0].numpy()
    probs = pd.Series(p, index=[id2label[i] for i in range(len(p))])
    review = bool(probs.max() < float(cfg["review_threshold"]))
    return probs.idxmax(), probs, review


@st.cache_resource
def load_bilstm(bundle_dir: str):
    """Load the Keras model, its settings and its vocabulary from Member 4's folder."""
    from tensorflow import keras
    folder = Path(bundle_dir)
    model = keras.models.load_model(folder / "best_bilstm.keras", compile=False)

    found = {}

    def collect(node):
        # settings may be nested, or stored as JSON text (Keras tokenizer files do this)
        if isinstance(node, str) and node[:1] in "{[":
            try:
                node = json.loads(node)
            except ValueError:
                return
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("word_index", "vocabulary", "vocab", "oov_index", "oov_token",
                         "sequence_length", "max_length", "max_len", "token_pattern"):
                    found.setdefault(k, v)
                collect(v)

    for f in sorted(folder.glob("*.json")):
        collect(json.loads(f.read_text(encoding="utf-8")))

    words = found.get("word_index") or found.get("vocabulary") or found.get("vocab")
    if isinstance(words, str):
        words = json.loads(words)
    if isinstance(words, list):              # list position = word id
        words = {w: i for i, w in enumerate(words)}
    if not words:
        raise ValueError(f"no vocabulary found in the .json files in {folder}")

    oov = found.get("oov_index", words.get(found.get("oov_token")))
    length = (found.get("sequence_length") or found.get("max_length")
              or found.get("max_len") or model.input_shape[1])
    cfg = {"oov_index": int(1 if oov is None else oov),
           "sequence_length": int(length),
           "token_pattern": found.get("token_pattern") or r"(?u)\b\w+\b|[$%]",
           "guessed": [n for n, missing in (("unknown-word id", oov is None),
                                            ("token pattern", not found.get("token_pattern"))) if missing]}
    return model, cfg, words


def predict_bilstm(bundle_dir, clean):
    import numpy as np
    model, cfg, word_index = load_bilstm(str(bundle_dir))
    if cfg["guessed"]:
        st.warning(f"BiLSTM: not in the saved files, so assumed: {', '.join(cfg['guessed'])}.")
    oov, L = cfg["oov_index"], cfg["sequence_length"]
    ids = [word_index.get(t, oov) for t in re.findall(cfg["token_pattern"], clean)] or [oov]
    x = np.zeros((1, L), dtype=np.int32)
    ids = ids[:L]
    x[0, :len(ids)] = ids
    probs = pd.Series(np.asarray(model.predict(x, verbose=0))[0], index=CLASSES)
    return probs.idxmax(), probs, ""


with tab_try:
    st.subheader("Upload a document and see what type it is")
    out_dir = Path(st.sidebar.text_input("Models folder", "models"))
    models_dir, vec_dir = out_dir / "models", out_dir / "vectorizers"
    sk_files = sorted(models_dir.glob("*.joblib")) if models_dir.exists() else []
    vec_files = sorted(vec_dir.glob("*.joblib")) if vec_dir.exists() else []
    bilstm_hits = list(out_dir.rglob("best_bilstm.keras")) if out_dir.exists() else []

    distil_hits = ([p.parent for p in out_dir.rglob("routing_config.json")
                    if (p.parent / "model").is_dir() and (p.parent / "tokenizer").is_dir()]
                   if out_dir.exists() else [])
    distil_zips = list(out_dir.rglob("distilbert_handoff.zip")) if out_dir.exists() else []
    if not distil_hits and distil_zips:
        st.info(f"Found `{distil_zips[0].name}` but it isn't unzipped yet.")
        if st.button("Unzip the DistilBERT bundle"):
            import zipfile
            with st.spinner("Unzipping (~250 MB)..."):
                with zipfile.ZipFile(distil_zips[0]) as z:
                    z.extractall(out_dir / "distilbert_handoff")
            st.rerun()

    # entries: (display name, kind, path)
    entries = [(p.stem, "sk", p) for p in sk_files]
    if bilstm_hits:
        entries.append(("bilstm_glove", "bilstm", bilstm_hits[0].parent))
    if distil_hits:
        entries.append(("distilbert", "distilbert", distil_hits[0]))

    if not entries:
        st.warning(
            f"No models found in `{out_dir}/`. Download the `outputs` folder from Google Drive "
            "(GraduationProject_depi/outputs) and put it next to this app. "
            "It needs `models/*.joblib` and `vectorizers/*.joblib`; the BiLSTM needs its `bilstm_handoff` folder.")
    else:
        st.caption(f"Found {len(sk_files)} classic model(s), {len(vec_files)} vectorizer(s)"
                   + (", the BiLSTM" if bilstm_hits else "") + (", DistilBERT" if distil_hits else "") + ".")

        source = st.radio("Input", ["Type your own", "Upload a file", "Use a sample"], horizontal=True)
        initial, key = "", "typed"
        if source == "Upload a file":
            uploaded = st.file_uploader("Upload a document", type=["pdf", "docx", "txt", "png", "jpg", "jpeg", "tif"])
            key = "file_none"
            if uploaded is not None:
                try:
                    initial, key = extract_text(uploaded), f"file_{uploaded.file_id}"
                    if not initial.strip():
                        st.warning("No text could be read from this file (is it a scan? Images need OCR set up).")
                except Exception as e:
                    st.error(f"Could not read this file: {e}")
        elif source == "Use a sample":
            sample = st.pills("Load a sample", list(SAMPLES))
            initial, key = SAMPLES.get(sample, ""), f"sample_{sample}"
        text = st.text_area("Type or paste your text here" if source == "Type your own"
                            else "Document text (you can edit it)", value=initial, height=160, key=key)

        mode = st.radio("Mode", ["Compare all models", "Single model"], horizontal=True)
        chosen = entries if mode == "Compare all models" else [
            st.selectbox("Model", entries, format_func=lambda e: e[0])]

        if st.button("Classify", type="primary") and text.strip():
            clean = clean_text(text)
            with st.expander("Text as the models see it (after the team's cleaning)"):
                st.write(clean[:1500] + (" ..." if len(clean) > 1500 else ""))

            results, details = [], {}
            for name, kind, path in chosen:
                try:
                    flag = ""
                    if kind == "sk":
                        label, probs, note = predict_sklearn(path, vec_files, clean)
                    elif kind == "bilstm":
                        label, probs, note = predict_bilstm(path, clean)
                    else:                                   # DistilBERT reads the raw text itself
                        label, probs, review = predict_distilbert(path, text)
                        note, flag = "", ("low confidence: send to human review" if review else "")
                    conf = float(probs.max()) if probs is not None and not note else None
                    results.append({"Model": name, "Prediction": label, "Confidence": conf, "Note": flag})
                    details[name] = (probs, note)
                except Exception as e:
                    results.append({"Model": name, "Prediction": f"error: {e}", "Confidence": None, "Note": ""})

            res = pd.DataFrame(results)
            ok = res[~res["Prediction"].str.startswith("error")]["Prediction"]
            if len(ok):
                top = ok.value_counts()
                st.success(f"**{top.index[0]}**" + (f"  ({top.iloc[0]} of {len(ok)} models agree)" if len(ok) > 1 else ""))
                st.info(f"{top.index[0]} goes to the **{ROUTER.routes[top.index[0]]}** department.")
            st.dataframe(res, hide_index=True, width="stretch", column_config={
                "Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0)})

            for name, (probs, note) in details.items():
                if probs is not None:
                    with st.expander(f"Class scores: {name}"):
                        st.bar_chart(probs)
                        if note:
                            st.caption(note)