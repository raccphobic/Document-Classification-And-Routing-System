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
import streamlit as st

st.set_page_config(page_title="Document Classifier Models", page_icon="📄", layout="wide")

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
    "BiLSTM + GloVe": {
        "family": "Deep learning", "owner": "Member 4",
        "setup": "BiLSTM (64 units), frozen GloVe embeddings, sequence length 128, tracked with MLflow",
        "accuracy": 0.9750, "macro_f1": 0.9753, "weighted_f1": None, "errors": None,
        "train_seconds": 66.8, "proba": True,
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
}

# BiLSTM test results (Member 4 notebook, test split evaluated once)
BILSTM_TEST = {"accuracy": 0.9739, "macro_precision": 0.9742, "macro_recall": 0.9740,
               "macro_f1": 0.9740, "weighted_f1": 0.9740}
BILSTM_TEST_REPORT = {
    "Application": (0.9930, 0.9692, 0.9809, 292), "Complaint": (0.9933, 0.9933, 0.9933, 298),
    "Contract": (0.9897, 0.9966, 0.9931, 290), "Correspondence": (0.9172, 0.9422, 0.9295, 294),
    "Invoice": (0.9522, 0.9426, 0.9474, 296), "Request": (1.0, 1.0, 1.0, 291)}
BILSTM_TEST_CM = [  # rows = actual, columns = predicted
    [283, 0, 0, 8, 1, 0], [0, 296, 2, 0, 0, 0], [0, 0, 289, 0, 1, 0],
    [2, 2, 1, 277, 12, 0], [0, 0, 0, 17, 279, 0], [0, 0, 0, 0, 0, 291]]

BILSTM_EXPERIMENTS = pd.DataFrame([
    ("BiLSTM_64_GloVe_128", 128, 64, False, 3665506, 0.9750, 0.9753, 66.8),
    ("BiLSTM_64_GloVe_320", 320, 64, False, 3665506, 0.9722, 0.9723, 51.8),
    ("BiLSTM_128_GloVe_320", 320, 128, False, 3819618, 0.9710, 0.9711, 58.1),
    ("BiLSTM_64_GloVe_256", 256, 64, False, 3665506, 0.9699, 0.9701, 51.5),
    ("BiLSTM_64_GloVe_192", 192, 64, False, 3665506, 0.9688, 0.9691, 45.4),
    ("BiLSTM_64_GloVeFT_320", 320, 64, True, 3665506, 0.9688, 0.9690, 33.2),
], columns=["experiment", "seq_len", "lstm_units", "embedding_trainable", "parameters",
            "val_accuracy", "val_macro_f1", "train_seconds"])

TFIDF_EXPERIMENTS = pd.DataFrame([
    ("(1, 2)", 5, 37098, 0.9796, 0.9797, 7.2), ("(1, 1)", 5, 12707, 0.9779, 0.9780, 3.5),
    ("(1, 2)", 2, 120080, 0.9767, 0.9769, 14.3), ("(1, 1)", 2, 32951, 0.9761, 0.9764, 4.2),
], columns=["ngram_range", "min_df", "n_features", "val_accuracy", "val_macro_f1", "train_seconds"])

ROUTING_TEST = pd.DataFrame({
    "threshold": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90],
    "automation_rate": [0.9972, 0.9938, 0.9909, 0.9875, 0.9841, 0.9790, 0.9756, 0.9710, 0.9642],
    "routing_accuracy": [0.9755, 0.9783, 0.9799, 0.9827, 0.9833, 0.9861, 0.9866, 0.9871, 0.9888],
})

SOURCE_ACCURACY = pd.DataFrame({
    "source": ["CFPB", "CUAD", "RVL", "synthetic"], "n": [298, 290, 809, 364],
    "accuracy": [0.9933, 0.9966, 0.9468, 1.0],
})

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def leaderboard() -> pd.DataFrame:
    rows = []
    for name, m in MODELS.items():
        rows.append({"Model": name, "Family": m["family"], "Owner": m["owner"],
                     "Accuracy": m["accuracy"], "Macro F1": m["macro_f1"],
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
st.title("📄 Document Classifier: Model Gallery")
st.caption("Six document types (Application, Complaint, Contract, Correspondence, Invoice, Request) · "
           "11,706 documents · 8,184 train / 1,761 validation / 1,761 test")

tab_overview, tab_detail, tab_bilstm, tab_try = st.tabs(
    ["🏆 Overview", "🔍 Model details", "🧠 BiLSTM deep dive", "⚡ Try it"])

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
            "Macro F1": st.column_config.ProgressColumn(format="%.4f", min_value=0.95, max_value=1.0),
            "Train time (s)": st.column_config.NumberColumn(format="%.1f"),
        })

    chart = alt.Chart(view).mark_bar().encode(
        x=alt.X("Macro F1:Q", scale=alt.Scale(domain=[0.95, 0.99])),
        y=alt.Y("Model:N", sort="-x"),
        color=alt.Color("Family:N"),
        tooltip=["Model", "Family", "Accuracy", "Macro F1"],
    ).properties(height=280)
    st.altair_chart(chart, width="stretch")

    st.info(
        "All models score within about 1.7 points of each other. The simple TF-IDF + Linear SVM "
        "beat the BiLSTM on validation (0.9848 vs 0.9753 macro F1), so bag-of-n-grams features are "
        "very strong on this dataset. Note that the BiLSTM was the only model also scored on the test set here.")

    with st.expander("TF-IDF configuration experiments (Logistic Regression, validation)"):
        st.dataframe(TFIDF_EXPERIMENTS, hide_index=True, width="stretch")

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

    if m["report"]:
        st.subheader("Per-class validation report")
        rep = report_df(m["report"])
        st.dataframe(rep.style.format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}", "Support": "{:.0f}"}),
                     width="stretch")
        f1 = rep["F1"].reset_index().rename(columns={"index": "Class"})
        st.altair_chart(
            alt.Chart(f1).mark_bar().encode(
                x=alt.X("Class:N", sort=CLASSES), y=alt.Y("F1:Q", scale=alt.Scale(domain=[0.9, 1.0])),
                tooltip=["Class", "F1"]).properties(height=260),
            width="stretch")
        weakest = rep["F1"].idxmin()
        st.caption(f"Weakest class: **{weakest}** (F1 {rep['F1'].min():.4f}). "
                   "Correspondence and Invoice are the most commonly confused classes across models.")
    else:
        st.info("The per-class validation report for this model isn't in the notebook output. "
                "See the BiLSTM deep dive tab for its test-set report.")

# ---------------- BiLSTM ----------------
with tab_bilstm:
    st.subheader("Test-set results (evaluated once)")
    cols = st.columns(5)
    for col, (k, v) in zip(cols, BILSTM_TEST.items()):
        col.metric(k.replace("_", " ").title(), f"{v:.4f}")

    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(heatmap(BILSTM_TEST_CM, CLASSES, "Confusion matrix (test)"), width="stretch")
    with right:
        st.markdown("**Per-class report**")
        st.dataframe(report_df(BILSTM_TEST_REPORT).style.format(
            {"Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}", "Support": "{:.0f}"}),
            width="stretch")
        st.markdown("**Accuracy by data source**")
        st.dataframe(SOURCE_ACCURACY, hide_index=True, width="stretch")
        st.caption("RVL is the scanned (OCR-noisy) source with 3 classes, so it is the honest test of "
                   "telling document types apart.")

    st.subheader("Confidence thresholds: automate vs. send to human review")
    thr = st.slider("Confidence threshold", 0.50, 0.90, 0.80, 0.05)
    row = ROUTING_TEST.iloc[(ROUTING_TEST["threshold"] - thr).abs().argmin()]
    a, b = st.columns(2)
    a.metric("Automated", f"{row['automation_rate']:.1%}")
    b.metric("Accuracy of automated docs", f"{row['routing_accuracy']:.1%}")
    long = ROUTING_TEST.melt("threshold", var_name="metric", value_name="value")
    st.altair_chart(
        alt.Chart(long).mark_line(point=True).encode(
            x="threshold:Q", y=alt.Y("value:Q", scale=alt.Scale(domain=[0.96, 1.0])), color="metric:N"
        ).properties(height=260), width="stretch")

    with st.expander("All BiLSTM experiments (validation)"):
        st.dataframe(BILSTM_EXPERIMENTS, hide_index=True, width="stretch")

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


@st.cache_resource
def load_bilstm(bundle_dir: str):
    import tensorflow as tf
    b = Path(bundle_dir)
    cfg = json.loads((b / "model_config.json").read_text())
    word_index = json.loads((b / "tokenizer.json").read_text())["word_index"]
    model = tf.keras.models.load_model(b / "best_bilstm.keras", compile=False)
    return model, cfg, word_index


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


def predict_bilstm(bundle_dir, clean):
    import numpy as np
    model, cfg, word_index = load_bilstm(str(bundle_dir))
    oov, L = cfg["oov_index"], cfg["sequence_length"]
    ids = [word_index.get(t, oov) for t in re.findall(cfg["token_pattern"], clean)] or [oov]
    x = np.zeros((1, L), dtype=np.int32)
    ids = ids[:L]
    x[0, :len(ids)] = ids
    probs = pd.Series(np.asarray(model.predict(x, verbose=0))[0], index=CLASSES)
    return probs.idxmax(), probs, ""


with tab_try:
    st.subheader("Upload a document and see what type it is")
    out_dir = Path(st.sidebar.text_input("Outputs folder", "outputs"))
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

        uploaded = st.file_uploader("Upload a document", type=["pdf", "docx", "txt", "png", "jpg", "jpeg", "tif"])
        initial, key = "", "pasted"
        if uploaded is not None:
            try:
                initial, key = extract_text(uploaded), f"file_{uploaded.file_id}"
                if not initial.strip():
                    st.warning("No text could be read from this file (is it a scan? Images need OCR set up).")
            except Exception as e:
                st.error(f"Could not read this file: {e}")
        else:
            sample = st.pills("...or load a sample", list(SAMPLES))
            initial, key = SAMPLES.get(sample, ""), f"sample_{sample}"
        text = st.text_area("Document text (you can edit it)", value=initial, height=160, key=key)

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
            st.dataframe(res, hide_index=True, width="stretch", column_config={
                "Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0)})

            for name, (probs, note) in details.items():
                if probs is not None:
                    with st.expander(f"Class scores: {name}"):
                        st.bar_chart(probs)
                        if note:
                            st.caption(note)