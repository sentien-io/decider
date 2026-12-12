---
language: en
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
base_model: tasksource/ModernBERT-base-nli
tags:
- natural-language-inference
- fact-verification
- hallucination-detection
---

# Decider Medium

![Decider by Sentien™](https://huggingface.co/SentienIO/decider-medium/resolve/v0.3/assets/decider.png)

[Try the demo](https://www.sentien.io/decider) · [Hugging Face collection](https://huggingface.co/collections/SentienIO/decider-6b1ccad65b9fb3c9ec415ce5) · [GitHub](https://github.com/sentien-io/decider) · [Apache 2.0](https://github.com/sentien-io/decider/blob/main/LICENSE)

**Decider** checks an English statement against text you supply. Use it to flag a chatbot answer that contradicts a policy or adds a detail the policy never mentions.

Decider Medium is based on [ModernBERT-base NLI](https://huggingface.co/tasksource/ModernBERT-base-nli) and fine-tuned on 114,455 pairs plus replay data. The **512-token** limit covers both inputs. Long passages may lose evidence.

![Decider Small illustrates support, contradiction and missing evidence against one policy.](https://huggingface.co/SentienIO/decider-medium/resolve/v0.3/assets/claims.png)

[Public notebook](https://huggingface.co/SentienIO/decider-medium/resolve/main/decider.ipynb?download=true) · [Colab](https://colab.research.google.com/github/sentien-io/decider/blob/main/examples/decider.ipynb) · [Decider Small](https://huggingface.co/SentienIO/decider-small)

## Try it on CPU

```sh
python -m pip install "torch>=2.6,<3" "transformers>=5.24.1,<6"
```

```python
import json
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification

size = "medium"
repo = f"SentienIO/decider-{size}"
revision = "v0.3"
tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision).eval()
with open(hf_hub_download(repo, "thresholds.json", revision=revision)) as file:
    threshold = json.load(file)["global"]

policy = (
    "Unopened items can be returned within 30 days of delivery. "
    "Final sale items cannot be returned."
)
claims = [
    "Customers can return unopened items within 30 days.",
    "Final sale items are eligible for returns.",
    "Returns require a receipt.",
]

inputs = tokenizer([policy] * len(claims), claims, padding=True, truncation="only_first",
                   max_length=model.config.decision_max_length, return_tensors="pt")
with torch.inference_mode():
    scores = model(**inputs).logits.softmax(-1)[:, model.config.label2id["entailment"]]
for claim, score in zip(claims, scores.tolist(), strict=True):
    print(json.dumps({"claim": claim, "supported": score >= threshold, "p_supported": score}))
```

The policy rules out final-sale returns but says nothing about receipts. Both count as unsupported when the support score falls below **0.3919**.

[Benchmarks, CPU timings and limitations](https://huggingface.co/SentienIO/decider-medium/blob/main/evaluation.md)
