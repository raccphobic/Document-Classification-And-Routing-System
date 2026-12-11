\
"""Inference for the DistilBERT document classifier.

    from inference import load_bundle, predict_document, route_document
    bundle = load_bundle(".")                       # folder that contains this file
    route_document(raw_text, bundle)

Pipeline: raw text -> preprocess.to_text_light -> tokenizer -> DistilBERT -> temperature scaling -> routing.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import preprocess  # noqa: E402  (shared Member 1 cleaning rules)


def load_bundle(path=None, device="cpu"):
    root = Path(path) if path else _HERE
    cfg = json.loads((root / "routing_config.json").read_text(encoding="utf-8"))
    labels = json.loads((root / "label_mapping.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in labels["id2label"].items()}
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
    model = AutoModelForSequenceClassification.from_pretrained(root / "model").to(device).eval()
    return {"model": model, "tokenizer": tokenizer, "id2label": id2label, "device": device,
            "max_length": int(cfg["max_length"]), "temperature": float(cfg["temperature"]),
            "threshold": float(cfg["review_threshold"]), "routing": cfg["routing_table"],
            "review_destination": cfg["review_destination"], "config": cfg}


@torch.no_grad()
def predict_probabilities(texts, bundle, batch_size=32):
    """Calibrated class probabilities for a list of RAW documents. Rows align with `texts`."""
    cleaned = [preprocess.preprocess(t)["text_light"] for t in texts]
    out = []
    for i in range(0, len(cleaned), batch_size):
        enc = bundle["tokenizer"](cleaned[i:i + batch_size], truncation=True, max_length=bundle["max_length"],
                                  padding=True, return_tensors="pt").to(bundle["device"])
        logits = bundle["model"](**enc).logits.float()
        out.append(F.softmax(logits / bundle["temperature"], dim=-1).cpu())
    return torch.cat(out)


def predict_document(raw_text, bundle, top_k=3):
    probs = predict_probabilities([raw_text], bundle)[0]
    order = torch.argsort(probs, descending=True).tolist()
    id2label = bundle["id2label"]
    return {"predicted_class": id2label[order[0]], "confidence": float(probs[order[0]]),
            "top_k": [{"class": id2label[i], "probability": float(probs[i])} for i in order[:top_k]],
            "probabilities": {id2label[i]: float(probs[i]) for i in range(len(probs))}}


def route_document(raw_text, bundle, top_k=3):
    res = predict_document(raw_text, bundle, top_k)
    review = res["confidence"] < bundle["threshold"]
    res["needs_human_review"] = bool(review)
    res["destination"] = bundle["review_destination"] if review else bundle["routing"][res["predicted_class"]]
    res["threshold"] = bundle["threshold"]
    res["model_version"] = bundle["config"].get("model_version")
    return res
