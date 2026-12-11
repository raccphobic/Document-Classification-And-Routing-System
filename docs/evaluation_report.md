# Evaluation report

## Data
8,184 train / 1,761 validation / 1,761 test documents, six balanced classes, in `data/processed/`.

## Validation results (model selection)
| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| DistilBERT | 0.9869 | 0.9870 | 0.9869 |
| TF-IDF + Linear SVM | 0.9847 | 0.9848 | 0.9847 |
| TF-IDF + Logistic Regression | 0.9796 | 0.9797 | 0.9796 |
| TF-IDF + Naive Bayes | 0.9767 | 0.9768 | 0.9767 |
| TF-IDF + Logistic Regression (baseline) | 0.9761 | 0.9764 | 0.9762 |
| BiLSTM + GloVe | 0.9744 | 0.9747 | 0.9745 |
| TF-IDF + Random Forest | 0.9682 | 0.9686 | 0.9684 |

Source: saved notebook outputs. **Selected model: DistilBERT** (highest validation macro F1).

## DistilBERT on the test set
Accuracy 0.9847, macro F1 0.9847, 27 errors in 1,761 documents.

| Source | Classes | Documents | Accuracy | Errors |
|---|---|---|---|---|
| CFPB | Complaint | 298 | 1.0000 | 0 |
| CUAD | Contract | 290 | 0.9966 | 1 |
| RVL | Application, Correspondence, Invoice | 809 | 0.9679 | 26 |
| bitext | Request | 291 | 1.0000 | 0 |
| synthetic | Invoice | 73 | 1.0000 | 0 |

## Limitations
- **Source and class are almost the same thing.** Complaint comes only from CFPB, Contract only from CUAD, Request only from synthetic text; Application, Correspondence and most Invoices come from RVL. A model can score well by recognising the style of a source.
- **Application means resume.** All Application training documents are RVL resumes, so application letters and forms may be misclassified.
- The scores are therefore likely to be optimistic for real company documents.
