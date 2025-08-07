import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import json
import os

# === Paths ===
MODEL_DIR = "../ed_classifier"
LABEL_FILE = os.path.join(MODEL_DIR, "label_names.json")

EMOTION_LABELS = {
    "guilt", "anxiety", "shame", "sadness", "fear", "hopelessness",
    "self_criticism", "embarrassment", "hope", "confidence", "calm",
    "self_acceptance", "gratitude", "relief", "pride", "motivation"
}

def get_label_type(label):
    return "Emotion" if label in EMOTION_LABELS else "Behavior"

print("🔁 Loading model and tokenizer...")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

with open(LABEL_FILE, "r") as f:
    label_names = json.load(f)

print("\n📝 Please describe your day:")
prompt = (
    "Describe how your day went in terms of eating, emotions, and any strategies you used to cope. "
    "Include any specific behaviors (e.g., skipping meals, bingeing, following a meal plan), "
    "emotional states (e.g., guilt, shame, hope), or support you received (e.g., therapy, reaching out to someone).\n"
)
journal_input = input(prompt)

inputs = tokenizer(journal_input, return_tensors="pt", truncation=True, padding=True)

with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.sigmoid(outputs.logits).squeeze().tolist()

top_n = 5
top_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:top_n]

print("\n📊 Top 5 Predicted Labels:\n")
for i in top_indices:
    label = label_names[i]
    label_type = get_label_type(label)
    prob = probs[i]
    print(f"{label} ({label_type}): {prob:.3f}")
