#!/usr/bin/env python3
"""Classify new text with the fine-tuned XLM-R model (no retraining).

Model: transformers_approach/xlm_roberta_base_multilingual/model
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parent / "xlm_roberta_base_multilingual" / "model"
MAX_LENGTH = 256


def load_model(model_dir: Path = MODEL_DIR):
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))

    # config JSON stores id2label keys as strings -> normalize to int
    model.config.id2label = {int(k): v for k, v in model.config.id2label.items()}

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model.to(device).eval()
    return model, tokenizer, device


@torch.no_grad()
def predict(text, model, tokenizer, device, max_length: int = MAX_LENGTH):
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_length
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze(0).float().cpu().numpy()

    idx = int(probs.argmax())
    id2label = model.config.id2label
    return {
        "predicted_category": id2label[idx],
        "confidence": float(probs[idx]),
        "probabilities": {id2label[i]: float(p) for i, p in enumerate(probs)},
    }


def main():
    parser = argparse.ArgumentParser(description="XLM-R topic classifier")
    parser.add_argument("--text", "-t", help="Text to classify")
    parser.add_argument("--file", "-f", type=Path, help="Read text from a file")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = parser.parse_args()

    model, tokenizer, device = load_model()
    print(f"Device: {device}")

    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        text = input("Enter text: ")

    result = predict(text, model, tokenizer, device, args.max_length)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"\nPredicted category: {result['predicted_category']}")
        print(f"Confidence: {result['confidence']:.2%}\n")
        print("All probabilities:")
        for cat, p in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
            print(f"  {cat:<20} {p:.2%}")


if __name__ == "__main__":
    main()

# python3 transformers_approach/inference.py --text "كشفت الصين عن روبو عسكري كيشبه البشر بالحجم الطبيعي، قادر باش ينفذ مهام قتالية وينسق مع ذئاب روبوتية، في
# استعراض لبُعد جديد محتمل من أبعاد الحرب غير المأهولة.

# وطوّرت شركة "مجموعة الصناعات الشمالية الصينية"النموذج الأولي ديال الروبو، وهي شركة دفاعية مملوكة للدولة.

# وجرى عرض هاذ الروبو وهو يزرع عبوة ناسفة، وكيوجه أربعة روبوتات عندها رجلين للتحرك والتقدم عبر منطقة تحاكي ساحة
# معركة."