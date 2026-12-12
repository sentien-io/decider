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

**Does the evidence support the claim?** Decider reads an English passage and a statement together. It scores three possibilities — the passage supports the statement, contradicts it, or leaves it unanswered.

Use it to check an AI answer against retrieved documents, catch errors in a summary, or flag a support reply that promises more than your policy allows. Decider only sees the text you provide.

**Decider Small** uses a six-layer RoBERTa model based on [MiniLM2 NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768). **Decider Medium** uses a project checkpoint derived from [ModernBERT-base NLI](https://huggingface.co/tasksource/ModernBERT-base-nli).

![Small supports a 30-day return, contradicts a final-sale return, and finds no evidence for a receipt requirement.](https://huggingface.co/SentienIO/decider-medium/resolve/v0.3/assets/claims.png)

*Figure 1. Three claims checked independently against one policy. Each percentage is the highest model score, rounded to one decimal place.*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sentien-io/decider/blob/main/examples/decider.ipynb) · [Small weights](https://huggingface.co/SentienIO/decider-small) · [Medium weights](https://huggingface.co/SentienIO/decider-medium) · [Download the public notebook](https://huggingface.co/SentienIO/decider-medium/resolve/v0.3/decider.ipynb?download=true)

The GitHub Colab link requires repository access. Anyone can upload the public notebook to Colab and run both models on CPU.

## Run on CPU

Install `torch>=2.6,<3` and `transformers>=5.24.1,<6` in Python 3.11+. Use `claims = claims[:1]` for a single prediction. The notebook also handles oversized statements.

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

## Choose a model

| Checkpoint | FP32 download | Token limit | Support cutoff | Median CPU time¹ |
|---|---:|---:|---:|---:|
| Decider Small | 328 MB | 256 | 0.3873 | 8.16 ms |
| Decider Medium | 598 MB | 512 | 0.3919 | 22.31 ms |

¹ One short pair on an Intel Core i9-14900F with four threads, 26 tokens for Small and 25 for Medium. These are warm v0.2 measurements with the same weights.

![The cross-encoder reads both inputs together. Small scores support at 0.9980 for the first claim, above its cutoff of 0.3873.](https://huggingface.co/SentienIO/decider-medium/resolve/v0.3/assets/inference.png)

*Figure 2. Small on the first claim in Figure 1. The three scores sum to one. The binary decision compares the support score with the chosen cutoff.*

## Training and calibration

Decider Small started from the six-layer RoBERTa cross-encoder `cross-encoder/nli-MiniLM2-L6-H768`. Decider Medium started from a project NLI checkpoint derived from `tasksource/ModernBERT-base-nli`. Both used 114,455 evidence and statement pairs with soft three-way targets. Each full epoch added 49,052 draws from a pool of 42,660 replay examples. [Small base](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) · [Medium base](https://huggingface.co/tasksource/ModernBERT-base-nli)

Small was selected at epoch 5.5 (step 56,210) and Medium at epoch 3.5 (step 35,770). We selected checkpoints on project development data and calibrated support cutoffs for balanced accuracy using 6,031 validation and 3,270 hard development examples. The cutoffs were frozen before the full public runs. Input limits include special tokens. We truncate evidence first and use longest-first truncation if the statement alone prevents the pair from fitting. Late evidence can be lost.

## Public benchmarks

| Model at 0.5 | HoVer accuracy | RAGTruth hallucination F1 | SciTail accuracy |
|---|---:|---:|---:|
| Decider Small | 57.98% | **53.39%** | 78.60% |
| Decider Medium | **73.15%** | 48.25% | **85.28%** |
| Jev 1.14 | 76.75% | 75.12% | — |
| Kev 4B r10 | 59.68% | 67.52% | — |
| Laya | 55.75% | 48.82% | — |

Bold marks the higher score between the two Decider variants. Jev, Kev and Laya scores come from the pinned leaderboard. Dashes indicate unavailable full-split results. HoVer and RAGTruth are two public Decision Index components. The full Index also requires private evaluations. [Leaderboard snapshot](https://huggingface.co/spaces/multimodalart/jev-decision-index/blob/ef514b2341041e31d20ac0515271d5b3582b3022/data/index.json) · [Scorer](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d)

We scored the frozen GPU BF16 predictions with the pinned scorer. HoVer uses all 4,000 development claims and annotated Wikipedia titles and introductions in first-mention order. Support requires `P(supported) >= 0.5`. RAGTruth uses all 2,700 test responses with the generation prompt as evidence. A response counts as hallucinated when `1 - P(supported) >= 0.5`. Of 943 positives, Small caught 737 and Medium caught 511. [HoVer split](https://github.com/hover-nlp/hover/tree/39b84697f196308f398a251a7aea9b82ae0f0562) · [RAGTruth split](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe)

SciTail uses the complete 2,126-pair test split in TSV format, scored on CPU in FP32 with batches of 16. Small got 1,671 correct and Medium got 1,813. Their AUROCs were 0.8577 and 0.9036. Training logs monitored 600 of these pairs. On the other 1,526, the models got 1,185 and 1,293 correct respectively. [SciTail](https://huggingface.co/datasets/allenai/scitail)

### At the shipped global cutoffs

| Model | Cutoff | HoVer accuracy | RAGTruth hallucination F1 | SciTail accuracy |
|---|---:|---:|---:|---:|
| Decider Small | 0.3873 | 58.60% | 52.92% | 78.69% |
| Decider Medium | 0.3919 | 72.60% | 40.68% | 85.09% |

Lowering the support cutoff makes the classifier accept more responses. Medium’s hallucination recall fell from 54.19% to 40.62% at its global cutoff. Use 0.5 to reproduce the primary comparison.

### Public benchmark breakdown at 0.5

| Model and task | 95% interval | Precision | Recall | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Decider Small · HoVer | 56.55–59.37% | 70.22% | 27.70% | 235 | 1,446 |
| Decider Medium · HoVer | 71.71–74.61% | 72.59% | 74.40% | 562 | 512 |
| Decider Small · RAGTruth | 50.39–56.09% | 40.54% | 78.15% | 1,081 | 206 |
| Decider Medium · RAGTruth | 45.43–51.05% | 43.49% | 54.19% | 664 | 432 |

Intervals cover the primary metric using 2,000 bootstrap draws grouped by source question or prompt (seed 5070). The positive class is support for HoVer and hallucination for RAGTruth.

| Model | HoVer 2-hop | 3-hop | 4-hop | RAGTruth data-to-text | QA | Summary |
|---|---:|---:|---:|---:|---:|---:|
| Decider Small | 69.72% | 53.35% | 53.42% | 73.75% | 27.32% | 36.04% |
| Decider Medium | 77.98% | 71.88% | 70.16% | 59.34% | 27.76% | 39.94% |

On RAGTruth, 2,690 Small inputs and 2,109 Medium inputs reached the token limit. Excluding 26 responses with identical normalized text in RAGTruth training yielded F1 of 53.89% and 48.44% respectively. The project audit found zero exact or near-matching HoVer or RAGTruth pairs in task and replay data, and zero exact normalized SciTail pairs. The upstream ModernBERT card lists ANLI, SciTail and HoVer-3way, so prior task exposure is possible.

### Training-time checks

Each column reports binary support accuracy at 0.5 on a 600-example sample monitored during training. The SciTail sample overlaps the full test results above.

| Model | ANLI | Climate-FEVER | SciTail | VitaminC |
|---|---:|---:|---:|---:|
| Decider Small | 57.67% | 75.17% | 81.17% | 70.83% |
| Decider Medium | 67.67% | 75.50% | 86.50% | 76.67% |

## CPU latency

These measurements used the v0.2 library and the same frozen weights as v0.3.

| Model | Combined tokens | Median | p95 |
|---|---:|---:|---:|
| Decider Small | 26 | 8.16 ms | 9.06 ms |
| Decider Small | 124 | 27.70 ms | 30.14 ms |
| Decider Small | 256 | 51.31 ms | 54.70 ms |
| Decider Medium | 25 | 22.31 ms | 30.38 ms |
| Decider Medium | 123 | 66.13 ms | 105.77 ms |
| Decider Medium | 249 | 126.32 ms | 144.20 ms |
| Decider Medium | 512 | 293.18 ms | 374.63 ms |

Measured on an Intel Core i9-14900F running Windows, PyTorch 2.14.1, FP32, batch size 1, four intra-op threads and one inter-op thread. Each length uses one synthetic evidence–statement pair, 20 warm-ups and 100 timed calls. Timings include tokenization, inference, softmax and the threshold decision. Model download and initialization took place before timing.

## Files

The FP32 `model.safetensors` SHA-256 is `c9c302f2a87122be7935ba01485e51e6ae26b4c9f8e67f483ab64f549ba5798d`. The snapshot includes the tokenizer, configuration, calibration and notebook. [Apache 2.0](LICENSE)
