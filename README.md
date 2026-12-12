# Decider v0.2

Decider estimates whether an English statement follows from supplied evidence. It returns probabilities for support, contradiction and insufficient evidence. A low support score can mean that the evidence leaves the question open.

| Checkpoint | FP32 weights | Combined tokens | Support cutoff | Selected epoch | Optimizer step |
|---|---:|---:|---:|---:|---:|
| [Decider (default)](https://huggingface.co/SentienIO/decider/tree/v0.2) | 328 MB | 256 | 0.3873 | 5.5 | 56,210 |
| [Decider ModernBERT v4](https://huggingface.co/SentienIO/decider-modernbert/tree/v0.2) | 598 MB | 512 | 0.3919 | 3.5 | 35,770 |

The default checkpoint carries forward the v0.1 weights. ModernBERT scored higher on multi-document claims and science entailment. The default model ran faster on CPU and detected more hallucinated responses at the shared 0.5 cutoff.

## Install and predict

Use Python 3.11 or later and a Git credential with read access to this private repository. The first call to `Decider()` downloads the public weights (328 MB) and tokenizer from Hugging Face. Later calls reuse the Hugging Face cache. [Public model and notebook](https://huggingface.co/SentienIO/decider/tree/v0.2)

```sh
python -m pip install "sentien-decider @ git+https://github.com/sentien-io/decider.git@v0.2"
```

```python
from sentien_decider import Decider

model = Decider()
# To use the larger checkpoint instead, set model = Decider(variant="modernbert")
result = model.predict("The museum closes at 6 pm.", "The museum closes at 6 pm.")
print(result.supported, result.p_supported)
```

The result also exposes `p_contradicted`, `p_insufficient`, and the applied `threshold`. The three probabilities sum to one. A negative support decision can mean either contradiction or missing evidence. Pass `threshold=0.5` to set a cutoff, or `use_case=...` to select a calibrated project use case by its key in `model.thresholds["use_cases"]`. An explicit threshold overrides calibration.

For offline use, download the tagged model snapshot once and pass its directory to `Decider(model_dir="/path/to/snapshot")`. CPU is the default. For a CUDA-enabled PyTorch installation use `Decider(device="cuda")`.

**Colab.** Download the notebook and use **File → Upload notebook** in Google Colab. It loads the public release with Transformers and runs on the default CPU runtime. [Download notebook](https://huggingface.co/SentienIO/decider/resolve/v0.2/decider.ipynb?download=true) · [Google Colab](https://colab.research.google.com/)

## Training and calibration

The default model started from the six-layer RoBERTa cross-encoder `cross-encoder/nli-MiniLM2-L6-H768`. ModernBERT v4 started from a project NLI checkpoint derived from `tasksource/ModernBERT-base-nli`. Both used 114,455 evidence and statement pairs with soft three-way targets. Each full epoch added 49,052 draws from a pool of 42,660 replay examples. [Default base](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) · [ModernBERT upstream](https://huggingface.co/tasksource/ModernBERT-base-nli)

We selected checkpoints on project development data and calibrated support cutoffs for balanced accuracy using 6,031 validation and 3,270 hard development examples. The cutoffs were frozen before the full public runs. Input limits include special tokens. We truncate evidence first and use longest-first truncation if the statement alone prevents the pair from fitting. Late evidence can be lost.

## Public benchmarks

| Model at 0.5 | HoVer accuracy | RAGTruth hallucination F1 | SciTail accuracy |
|---|---:|---:|---:|
| Decider | 57.98% | **53.39%** | 78.60% |
| Decider ModernBERT v4 | **73.15%** | 48.25% | **85.28%** |
| Jev 1.14 | 76.75% | 75.12% | — |
| Kev 4B r10 | 59.68% | 67.52% | — |
| Laya | 55.75% | 48.82% | — |

Bold marks the higher score between the two Decider variants. Jev, Kev and Laya scores come from the pinned leaderboard. Dashes indicate unavailable full-split results. HoVer and RAGTruth are two public Decision Index components. The full Index also requires private evaluations. [Leaderboard snapshot](https://huggingface.co/spaces/multimodalart/jev-decision-index/blob/ef514b2341041e31d20ac0515271d5b3582b3022/data/index.json) · [Scorer](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d)

We scored the frozen GPU BF16 predictions with the pinned scorer. HoVer uses all 4,000 development claims and annotated Wikipedia titles and introductions in first-mention order. Support requires `P(supported) >= 0.5`. RAGTruth uses all 2,700 test responses with the generation prompt as evidence. A response counts as hallucinated when `1 - P(supported) >= 0.5`. Of 943 positives, Decider caught 737 and ModernBERT caught 511. [HoVer split](https://github.com/hover-nlp/hover/tree/39b84697f196308f398a251a7aea9b82ae0f0562) · [RAGTruth split](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe)

SciTail uses the complete 2,126-pair test split in TSV format, scored on CPU in FP32 with batches of 16. Decider got 1,671 correct and ModernBERT got 1,813. Their AUROCs were 0.8577 and 0.9036. Training logs monitored 600 of these pairs. On the other 1,526, the models got 1,185 and 1,293 correct respectively. [SciTail](https://huggingface.co/datasets/allenai/scitail)

### At the shipped global cutoffs

| Model | Cutoff | HoVer accuracy | RAGTruth hallucination F1 | SciTail accuracy |
|---|---:|---:|---:|---:|
| Decider | 0.3873 | 58.60% | 52.92% | 78.69% |
| Decider ModernBERT v4 | 0.3919 | 72.60% | 40.68% | 85.09% |

Lowering the support cutoff makes the classifier accept more responses. ModernBERT’s hallucination recall fell from 54.19% to 40.62% at its global cutoff. Use 0.5 to reproduce the primary comparison.

### Public benchmark breakdown at 0.5

| Model and task | 95% interval | Precision | Recall | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Decider · HoVer | 56.55–59.37% | 70.22% | 27.70% | 235 | 1,446 |
| ModernBERT · HoVer | 71.71–74.61% | 72.59% | 74.40% | 562 | 512 |
| Decider · RAGTruth | 50.39–56.09% | 40.54% | 78.15% | 1,081 | 206 |
| ModernBERT · RAGTruth | 45.43–51.05% | 43.49% | 54.19% | 664 | 432 |

Intervals cover the primary metric using 2,000 bootstrap draws grouped by source question or prompt (seed 5070). The positive class is support for HoVer and hallucination for RAGTruth.

| Model | HoVer 2-hop | 3-hop | 4-hop | RAGTruth data-to-text | QA | Summary |
|---|---:|---:|---:|---:|---:|---:|
| Decider | 69.72% | 53.35% | 53.42% | 73.75% | 27.32% | 36.04% |
| ModernBERT | 77.98% | 71.88% | 70.16% | 59.34% | 27.76% | 39.94% |

On RAGTruth, 2,690 default inputs and 2,109 ModernBERT inputs reached the token limit. Excluding 26 responses with identical normalized text in RAGTruth training yielded F1 of 53.89% and 48.44% respectively. The project audit found zero exact or near-matching HoVer or RAGTruth pairs in task and replay data, and zero exact normalized SciTail pairs. The upstream ModernBERT card lists ANLI, SciTail and HoVer-3way, so prior task exposure is possible.

### Training-time checks

Each column reports binary support accuracy at 0.5 on a 600-example sample monitored during training. The SciTail sample overlaps the full test results above.

| Model | ANLI | Climate-FEVER | SciTail | VitaminC |
|---|---:|---:|---:|---:|
| Decider | 57.67% | 75.17% | 81.17% | 70.83% |
| ModernBERT | 67.67% | 75.50% | 86.50% | 76.67% |

## CPU latency

| Model | Combined tokens | Median | p95 |
|---|---:|---:|---:|
| Decider | 26 | 8.16 ms | 9.06 ms |
| Decider | 124 | 27.70 ms | 30.14 ms |
| Decider | 256 | 51.31 ms | 54.70 ms |
| ModernBERT | 25 | 22.31 ms | 30.38 ms |
| ModernBERT | 123 | 66.13 ms | 105.77 ms |
| ModernBERT | 249 | 126.32 ms | 144.20 ms |
| ModernBERT | 512 | 293.18 ms | 374.63 ms |

Measured on an Intel Core i9-14900F running Windows, PyTorch 2.14.1, FP32, batch size 1, four intra-op threads and one inter-op thread. Each length uses one synthetic evidence–statement pair, 20 warm-ups and 100 timed calls. Timings include tokenization, inference, softmax and the threshold decision. Model download and initialization took place before timing.

Run `python benchmarks/cpu.py` and `python benchmarks/cpu.py --variant modernbert` from the installed checkout.

## Project holdout

On 6,184 held-out decisions with project use-case calibration, Decider achieved 74.47% accuracy and 0.8405 AUROC. ModernBERT achieved 78.51% accuracy and 0.8666 AUROC. The Jev reference scored 86.79% and 0.9354. Both released models fell short of the project’s acceptance criteria.

## License

The package and fine-tuned weights use Apache License 2.0. [License](LICENSE)
