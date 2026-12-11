# Minimal inference with the exported BiLSTM bundle (no notebook state needed).
# Input must already be preprocessed with the shared pipeline (the `text_clean` form).
import json, re
import numpy as np
import tensorflow as tf

cfg = json.load(open("model_config.json"))
word_index = json.load(open("tokenizer.json"))["word_index"]
token_pattern = re.compile(cfg["token_pattern"])
model = tf.keras.models.load_model("best_bilstm.keras", compile=False)
L = cfg["sequence_length"]

def predict(text):
    ids = [word_index.get(t, cfg["oov_index"]) for t in token_pattern.findall(text)] or [cfg["oov_index"]]
    x = np.zeros((1, L), dtype=np.int32)
    ids = ids[:L]
    x[0, :len(ids)] = ids
    probs = np.asarray(model(x, training=False))[0]
    k = int(probs.argmax())
    return cfg["class_names"][k], float(probs[k])

if __name__ == "__main__":
    print(predict("invoice no 0 total amount due $ 0 payment terms net 0 days"))
