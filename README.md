![Decider by Sentien™](docs/assets/decider.png)

**Decider** checks an English statement against text you supply. Use it to flag a chatbot answer that contradicts a policy or adds a detail the policy never mentions.

[Try the demo](https://www.sentien.io/decider) · [Hugging Face collection](https://huggingface.co/collections/SentienIO/decider-6b1ccad65b9fb3c9ec415ce5) · [Apache 2.0](https://github.com/sentien-io/decider/blob/main/LICENSE)

| Model | Base | Pair limit | Best for |
|---|---|---:|---|
| [Decider Small](https://huggingface.co/SentienIO/decider-small) | MiniLM2 NLI | 256 tokens | Fast CPU checks |
| [Decider Medium](https://huggingface.co/SentienIO/decider-medium) | ModernBERT-base NLI | 512 tokens | Longer evidence |

![One returns policy, three outcomes: supported, contradicted and insufficient evidence.](docs/assets/claims.png)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sentien-io/decider/blob/main/examples/decider.ipynb) · [Download the public notebook](https://huggingface.co/SentienIO/decider-small/resolve/main/decider.ipynb?download=true)

## Quick start

Python 3.11+ required. Weights download on first use.

```sh
python -m pip install "sentien-decider @ git+https://github.com/sentien-io/decider.git@v0.3"
```

```python
from sentien_decider import Decider

model = Decider(variant="small")
policy = "Unopened items can be returned within 30 days of delivery. Final sale items cannot be returned."
print(model.predict(policy, "Final sale items are eligible for returns.").to_json())

claims = ["Customers can return unopened items within 30 days.", "Returns require a receipt."]
results = model.predict_batch([(policy, claim) for claim in claims], batch_size=16)
for claim, result in zip(claims, results):
    print(claim, result.supported)
```

**Not supported doesn’t always mean false.** The policy rules out final-sale returns but says nothing about receipts. Check `p_contradicted` and `p_insufficient` to tell the difference. Long inputs may lose evidence.

[Python & Jev-style examples](examples/claims.py) · [API guide](docs/usage.md) · [Benchmarks & training](docs/evaluation.md)
