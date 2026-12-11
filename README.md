# Decider v0.1

Decider v0.1 is an English cross-encoder that estimates whether a statement follows from the evidence you give it. It returns probabilities for supported, contradicted, and insufficient evidence. Use it to check grounded claims or flag responses for review. It cannot verify facts outside the supplied text.

## Model and training

We fine-tuned the six-layer, 768-hidden-size RoBERTa classifier from `cross-encoder/nli-MiniLM2-L6-H768`. The task corpus contained **114,455 evidence–statement pairs** with soft three-way targets. Each full epoch mixed those pairs with 49,052 draws from a 42,660-example replay pool (30% of training presentations). The development-selected checkpoint is from epoch 5.5, optimizer step 56,210. By that point training had presented 629,503 task examples and 269,786 replay examples, including repeats. [Base model](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768)

The combined input limit is 256 tokens, including special tokens. Decider truncates the evidence first to preserve the statement. If the statement prevents the pair from fitting, it uses longest-first truncation. Relevant evidence near the end of a long document can be lost. The default decision threshold is 0.3873 on the support probability. The public benchmarks use 0.5 for leaderboard comparability.

## Install and predict

Use Python 3.11 or later and a Git credential with read access to this private repository. The first call to `Decider()` downloads the public weights (328 MB) and tokenizer from Hugging Face. Later calls reuse the Hugging Face cache. [Public model and notebook](https://huggingface.co/SentienIO/decider/tree/v0.1)

```sh
python -m pip install "sentien-decider @ git+https://github.com/sentien-io/decider.git@v0.1"
```

```python
from sentien_decider import Decider

model = Decider()
result = model.predict("The museum closes at 6 pm.", "The museum closes at 6 pm.")
print(result.supported, result.p_supported)
```

The result also exposes `p_contradicted`, `p_insufficient`, and the applied `threshold`. The three probabilities sum to one. A negative support decision can mean either contradiction or missing evidence. Pass `threshold=0.5` to set a cutoff, or `use_case=...` to select a calibrated project use case by its key in `model.thresholds["use_cases"]`. An explicit threshold overrides calibration.

For offline use, download the tagged model snapshot once and pass its directory to `Decider(model_dir="/path/to/snapshot")`. CPU is the default. For a CUDA-enabled PyTorch installation use `Decider(device="cuda")`.

**Colab.** Download the notebook and use **File → Upload notebook** in Google Colab. It loads the public release with Transformers and runs on the default CPU runtime. [Download notebook](https://huggingface.co/SentienIO/decider/resolve/v0.1/decider.ipynb?download=true) · [Google Colab](https://colab.research.google.com/)

## Public benchmarks

| Model | HoVer accuracy | RAGTruth hallucination F1 |
|---|---:|---:|
| **Decider v0.1** | **57.98%** | **53.39%** |
| Jev 1.14 | 76.75% | 75.12% |
| Kev 4B r10 | 59.68% | 67.52% |
| Laya | 55.75% | 48.82% |

HoVer measures whether evidence from multiple Wikipedia articles supports a claim. We used the complete development split (4,000 claims), supplying the titles and introductions of the annotated articles in first-mention order. RAGTruth measures whether a generated response contains unsupported material. We used the complete test split (2,700 responses), with the generation prompt as evidence and the response as the statement.

Decider's scores come from its released checkpoint, evaluated in BF16 on GPU. The pinned Decision Index scorer counts support at `P(supported) >= 0.5` on HoVer and hallucination at `1 - P(supported) >= 0.5` on RAGTruth. The 95% source-group bootstrap intervals for Decider were 56.55–59.37% and 50.39–56.09%, respectively. The other three rows are published component scores from the pinned leaderboard. Decider outscored Laya on both tasks and trailed Kev and Jev on both. These two tasks cover only part of the Decision Index. [Leaderboard snapshot](https://huggingface.co/spaces/multimodalart/jev-decision-index/blob/ef514b2341041e31d20ac0515271d5b3582b3022/data/index.json) · [Scorer](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d)

The project overlap audit found zero exact or near-matching evaluation pairs in the task and replay corpora. Near matches required at least 80% overlap in the shorter claim’s five-word shingles and 50% in the shorter context’s shingles, with exact matching for short claims. Upstream pretraining and teacher exposure remain unknown. [HoVer split](https://github.com/hover-nlp/hover/tree/39b84697f196308f398a251a7aea9b82ae0f0562) · [RAGTruth split](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe)

## CPU latency

| Combined input length | Median | p95 |
|---|---:|---:|
| 26 tokens | 8.20 ms | 13.09 ms |
| 124 tokens | 26.14 ms | 42.68 ms |
| 256 tokens | 56.66 ms | 88.97 ms |

Measured on an Intel Core i9-14900F running Windows, PyTorch 2.14.1, FP32, batch size 1, four intra-op threads and one inter-op thread. Each length uses one synthetic evidence–statement pair, 20 warm-ups and 100 timed calls. Timings include tokenization, inference, softmax and the threshold decision. Model download and initialization took place before timing.

From a clone with the package installed, run `python benchmarks/cpu.py` to repeat the timing. [CPU benchmark](benchmarks/cpu.py)

## License

The package and fine-tuned weights use Apache License 2.0. [License](LICENSE)
