import json
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .systemone import answer_questions


@dataclass(frozen=True)
class Decision:
    supported: bool
    threshold: float
    p_supported: float
    p_contradicted: float
    p_insufficient: float

    def to_dict(self) -> dict:
        """Return JSON-compatible fields for use in an API or a batch result."""
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)


class Decider:
    """Load Small or Medium once and reuse it for single and batched predictions."""

    def __init__(self, model_dir=None, *, device="cpu", variant="small"):
        aliases = {"default": "small", "modernbert": "medium"}
        variant = aliases.get(variant, variant)
        if variant not in ("small", "medium"):
            raise ValueError("variant must be 'small' or 'medium'.")
        if model_dir is None:
            model_dir = snapshot_download(
                f"SentienIO/decider-{variant}",
                revision="v0.3",
                allow_patterns=[
                    "config.json", "model.safetensors", "tokenizer.json",
                    "tokenizer_config.json", "thresholds.json",
                ],
            )
        folder = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        ).to(device).eval()
        self.thresholds = json.loads((folder / "thresholds.json").read_text(encoding="utf-8"))
        self.max_length = self.model.config.decision_max_length
        labels = self.model.config.label2id
        self._indices = [labels[key] for key in ("entailment", "contradiction", "neutral")]

    def _cutoff(self, use_case, threshold):
        if threshold is None:
            if use_case is None:
                return self.thresholds["global"]
            try:
                return self.thresholds["use_cases"][use_case]
            except KeyError:
                raise ValueError(f"Unknown calibration use case {use_case!r}") from None
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        return float(threshold)

    @staticmethod
    def _validate(evidence, statement):
        if any(not isinstance(text, str) or not text.strip() for text in (evidence, statement)):
            raise ValueError("Supply nonempty evidence and statement strings.")

    def _encode(self, evidence, statement, **options):
        try:
            return self.tokenizer(evidence, statement, truncation="only_first",
                                  max_length=self.max_length, **options)
        except Exception as exc:
            if "Sequence to truncate too short" not in str(exc):
                raise
            if isinstance(evidence, list):
                # An oversized statement must only change truncation for its own pair.
                return [self._encode(a, b) for a, b in zip(evidence, statement, strict=True)]
            return self.tokenizer(evidence, statement, truncation="longest_first",
                                  max_length=self.max_length, **options)

    def _score(self, inputs, cutoff):
        logits = self.model(**inputs.to(self.model.device)).logits
        probabilities = logits.float().softmax(-1)[:, self._indices].tolist()
        return [Decision(p >= cutoff, cutoff, p, c, n) for p, c, n in probabilities]

    @torch.inference_mode()
    def predict(self, evidence: str, statement: str, *, use_case=None, threshold=None) -> Decision:
        """Score one pair. An explicit threshold takes priority over calibration."""
        self._validate(evidence, statement)
        cutoff = self._cutoff(use_case, threshold)
        return self._score(self._encode(evidence, statement, return_tensors="pt"), cutoff)[0]

    @torch.inference_mode()
    def predict_batch(self, pairs, *, batch_size=16, use_case=None, threshold=None) -> list[Decision]:
        """Score an iterable of (evidence, statement) pairs, preserving input order."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        cutoff = self._cutoff(use_case, threshold)
        iterator = iter(pairs)
        results = []
        # Limit tokenization memory and group similar lengths to reduce padding.
        while window := list(islice(iterator, 8 * batch_size)):
            for pair in window:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError("Each pair must contain an evidence string and a statement.")
                self._validate(*pair)
            evidence, statements = zip(*window)
            encoded = self._encode(list(evidence), list(statements))
            if isinstance(encoded, list):
                features = encoded
            else:
                features = [dict(zip(encoded.keys(), row)) for row in zip(*encoded.values())]
            order = sorted(range(len(features)), key=lambda i: len(features[i]["input_ids"]))
            ordered = [None] * len(window)
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                inputs = self.tokenizer.pad([features[i] for i in indices], return_tensors="pt")
                for i, result in zip(indices, self._score(inputs, cutoff), strict=True):
                    ordered[i] = result
            results.extend(ordered)
        return results

    def systemone(self, *, state, questions, model=None, threshold=0.5) -> dict:
        """Accept the Jev claim-support and unsupported-response question templates locally."""
        return answer_questions(self, state, questions, threshold)
