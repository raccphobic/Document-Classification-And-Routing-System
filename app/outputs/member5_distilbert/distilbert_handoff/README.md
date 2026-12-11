# DistilBERT document classifier - handoff bundle

Model version: `DistilBERT_len384_lr5e-5-20261210-6b37654e`  |  base model: `distilbert-base-uncased`  |  max length: 384  |  classes: Application, Complaint, Contract, Correspondence, Invoice, Request

## Use
```python
from inference import load_bundle, route_document
bundle = load_bundle(".")                  # run from the bundle folder, or pass its path
route_document("raw document text ...", bundle)
# -> predicted_class, confidence, top_k, probabilities, destination, needs_human_review
```
Requirements: python 3.10+, `torch`, `transformers` (trained with torch 2.14.1+cu130, transformers 5.24.1). CPU is enough for inference.

## Pipeline
raw text -> `preprocess.to_text_light` (shared Member 1 cleaning) -> DistilBERT tokenizer -> logits -> divide by temperature T=1.435 -> softmax -> if confidence < 0.85 send to `Human Review`, else map the class to its department.

## Files
`model/`, `tokenizer/`, `preprocess.py`, `inference.py`, `label_mapping.json`, `routing_config.json`, `metrics.json`, `*_classification_report.txt`, `predictions/`.

## Results (see `metrics.json` for everything)
- Validation macro-F1: 0.9870 | Test macro-F1: 0.9847 | Test accuracy: 0.9847
- Test, real (non-synthetic) rows only: macro-F1 0.9829 | RVL-only accuracy: 0.9679
- Test at threshold 0.85: automation 0.993, auto-routed accuracy 0.988
- CPU latency per document (1 thread): p50 277 ms, p95 543 ms

## Limitations - read before relying on the numbers
- **Routing table is a placeholder** (`routing_table_approved: false`). Departments must be approved by the team.
- Threshold source: validation policy.
- Five of six classes come from a single source each, so part of the score may reflect source style rather than document type. Request is synthetic/templated and scores near-perfectly; it has no real test documents.
- 3-4% of validation/test rows are exact duplicates of training rows (metrics excluding them are in `metrics.json`).
- Trained and evaluated on text only; no OCR/PDF parsing. Single training seed.
