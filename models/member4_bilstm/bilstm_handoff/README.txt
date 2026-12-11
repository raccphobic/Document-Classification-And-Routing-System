BiLSTM hand-off bundle (Member 4)
Model: BiLSTM_64_GloVe_192 | registered as DocumentClassificationBiLSTM v1 | MLflow run 721c2e5602d1440bbe9e23c67913c79a
Input: text_clean (shared preprocessing). Output: 6 softmax probabilities in label_id order 0=Application, 1=Complaint, 2=Contract, 3=Correspondence, 4=Invoice, 5=Request.
Probabilities are NOT calibrated (see Section 16 of the notebook); use val_probabilities.npy to fit the calibrator and test_probabilities.npy only for final reporting.
Run: python inference_example.py
