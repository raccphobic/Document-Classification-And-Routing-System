# Error analysis (DistilBERT, test set)

27 of 1,761 documents were misclassified.

| True class | Predicted | Count |
|---|---|---|
| Correspondence | Invoice | 10 |
| Invoice | Correspondence | 8 |
| Application | Correspondence | 3 |
| Correspondence | Contract | 2 |
| Correspondence | Application | 2 |
| Contract | Invoice | 1 |
| Application | Invoice | 1 |

- **Correspondence and Invoice** account for 18 of the 27 errors. Both come from scanned RVL documents.
- **Most errors are confident.** The median confidence of a wrong prediction is 0.94, and only 4 of 27 fall below the 0.70 review threshold, so manual review catches few mistakes.

## Next steps
1. Read the misclassified documents (join `distilbert_test.csv` to `data/processed/test.csv` on `id`) and record likely causes.
2. Add application letters and forms to the Application class.
3. Test on documents from a source not used in training.
