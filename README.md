![Decider by Sentien™](docs/assets/decider.png)

**Does the evidence support the claim?** Decider reads an English passage and a statement together. It scores three possibilities — the passage supports the statement, contradicts it, or leaves it unanswered.

Use it to check an AI answer against retrieved documents, catch errors in a summary, or flag a support reply that promises more than your policy allows. Decider only sees the text you provide.

**Decider Small** uses a six-layer RoBERTa model based on [MiniLM2 NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768). **Decider Medium** uses a project checkpoint derived from [ModernBERT-base NLI](https://huggingface.co/tasksource/ModernBERT-base-nli).

![Small supports a 30-day return, contradicts a final-sale return, and finds no evidence for a receipt requirement.](docs/assets/claims.png)

*Figure 1. Three claims checked independently against one policy. Each percentage is the highest model score, rounded to one decimal place.*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sentien-io/decider/blob/main/examples/decider.ipynb) · [Small weights](https://huggingface.co/SentienIO/decider-small) · [Medium weights](https://huggingface.co/SentienIO/decider-medium) · [Download the public notebook](https://huggingface.co/SentienIO/decider-small/resolve/v0.3/decider.ipynb?download=true)

The GitHub Colab link requires repository access. Anyone can upload the public notebook to Colab and run both models on CPU.

## Check one claim

Install from GitHub with Python 3.11+ and read access to this private repository.

```sh
python -m pip install "sentien-decider @ git+https://github.com/sentien-io/decider.git@v0.3"
```

```python
from sentien_decider import Decider

model = Decider()  # Small by default. Use Decider(variant="medium") for longer inputs.
policy = (
    "Unopened items can be returned within 30 days of delivery. "
    "Final sale items cannot be returned."
)
result = model.predict(policy, "Final sale items are eligible for returns.")
print(result.to_json())
```

Small returns the following scores, rounded here for readability.

```json
{
  "supported": false,
  "threshold": 0.3873,
  "p_supported": 0.0002,
  "p_contradicted": 0.9989,
  "p_insufficient": 0.0009
}
```

The high contradiction score points to a policy conflict. A high `p_insufficient` instead suggests looking for more evidence. Use `result.to_dict()` for a web framework that handles JSON serialization.

## Check a batch

Split a generated answer into individual claims so you can identify which sentence needs review.

```python
import json

claims = [
    "Customers can return unopened items within 30 days.",
    "Final sale items are eligible for returns.",
    "Returns require a receipt.",
]
pairs = [(policy, claim) for claim in claims]
results = model.predict_batch(pairs, batch_size=16)
flagged = [
    {"claim": claim, **decision.to_dict()}
    for claim, decision in zip(claims, results, strict=True)
    if not decision.supported
]
print(json.dumps(flagged, indent=2))
```

`predict_batch` accepts an iterable of pairs, groups similar lengths to reduce padding, and returns one `Decision` per pair in the original order. Reuse the loaded model. Reduce `batch_size` if memory is limited. [Runnable Python example](examples/claims.py) · [Notebook](examples/decider.ipynb)

## Use a Jev-style request

`systemone` accepts the two fixed question templates used in our Jev evaluation. It runs locally and returns a JSON-compatible `answers` object. The loaded checkpoint controls inference, even if an existing payload includes a `model` field.

```python
from sentien_decider import SUPPORT, HALLUCINATION

payload = {
    "state": {"evidence": policy, "claim": "Returns require a receipt."},
    "questions": {"receipt": SUPPORT},
}
answer = model.systemone(**payload)
print(answer["answers"]["receipt"]["choice"])  # NOT_SUPPORTED

risk = model.systemone(
    state={"prompt": policy, "response": "Final sale items are eligible for returns."},
    questions={"unsupported": HALLUCINATION},
)
print(risk["answers"]["unsupported"]["noul"])  # About 0.9998
```

`SUPPORT` accepts evidence text or a list of `{"title": "…", "text": "…"}` documents. It returns a choice and both probabilities, with a 0.5 choice cutoff by default. `HALLUCINATION` returns `1 - p_supported`, which includes missing evidence. Custom instructions and mixed question types raise `ValueError`. This adapter covers the two benchmark payloads only.

## Choose a model

| Checkpoint | FP32 download | Token limit | Support cutoff | Median CPU time¹ |
|---|---:|---:|---:|---:|
| Decider Small | 328 MB | 256 | 0.3873 | 8.16 ms |
| Decider Medium | 598 MB | 512 | 0.3919 | 22.31 ms |

¹ One short pair on an Intel Core i9-14900F with four threads, 26 tokens for Small and 25 for Medium. These are warm v0.2 measurements with the same weights.

![The cross-encoder reads both inputs together. Small scores support at 0.9980 for the first claim, above its cutoff of 0.3873.](docs/assets/inference.png)

*Figure 2. Small on the first claim in Figure 1. The three scores sum to one. The binary decision compares the support score with the chosen cutoff.*

The first call downloads the selected snapshot into the Hugging Face cache. Pass `device="cuda"` for a CUDA-enabled PyTorch installation or `model_dir="/path/to/snapshot"` to load a local copy. The v0.2 aliases `default` and `modernbert` still work.

Both prediction methods accept `threshold=0.5` for the public benchmark rule or `use_case="T01"` for a project calibration key. Inspect `model.thresholds["use_cases"]` for available keys. An explicit threshold takes precedence. Long inputs lose evidence first. When the statement itself is too long, both sides may be shortened.

## Public benchmarks

| Model at 0.5 | HoVer accuracy | RAGTruth hallucination F1 | SciTail accuracy |
|---|---:|---:|---:|
| Decider Small | 57.98% | **53.39%** | 78.60% |
| Decider Medium | **73.15%** | 48.25% | **85.28%** |
| Jev 1.14 | 76.75% | 75.12% | — |
| Kev 4B r10 | 59.68% | 67.52% | — |
| Laya | 55.75% | 48.82% | — |

The table compares full splits at a shared 0.5 cutoff. Jev, Kev and Laya use published leaderboard scores. Dashes mark unavailable results. We monitored 600 SciTail examples during training. [Training, thresholds, confidence intervals and CPU timings](docs/evaluation.md)

## License

Code and weights are available under [Apache 2.0](LICENSE).
