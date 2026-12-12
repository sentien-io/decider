import json
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class Decision:
    supported: bool
    threshold: float
    p_supported: float
    p_contradicted: float
    p_insufficient: float


class Decider:
    """Load a Decider checkpoint once and reuse it for successive decisions."""

    def __init__(self, model_dir=None, *, device="cpu", variant="default"):
        repositories = {
            "default": "SentienIO/decider",
            "modernbert": "SentienIO/decider-modernbert",
        }
        if variant not in repositories:
            raise ValueError("variant must be 'default' or 'modernbert'.")
        if model_dir is None:
            model_dir = snapshot_download(
                repositories[variant],
                revision="v0.2",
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

    @torch.inference_mode()
    def predict(self, evidence: str, statement: str, *, use_case=None, threshold=None) -> Decision:
        """Score one pair. An explicit threshold takes priority over calibration."""
        if any(not isinstance(text, str) or not text.strip() for text in (evidence, statement)):
            raise ValueError("Supply nonempty evidence and statement strings.")
        if threshold is None:
            if use_case is None:
                threshold = self.thresholds["global"]
            else:
                try:
                    threshold = self.thresholds["use_cases"][use_case]
                except KeyError:
                    raise ValueError(f"Unknown calibration use case {use_case!r}") from None
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        options = dict(max_length=self.model.config.decision_max_length, return_tensors="pt")
        try:
            inputs = self.tokenizer(evidence, statement, truncation="only_first", **options)
        except Exception as exc:
            if "Sequence to truncate too short" not in str(exc):
                raise
            inputs = self.tokenizer(evidence, statement, truncation="longest_first", **options)
        logits = self.model(**inputs.to(self.model.device)).logits
        probs = logits[0].float().softmax(-1).tolist()
        labels = self.model.config.label2id
        support = probs[labels["entailment"]]
        return Decision(
            supported=support >= threshold, threshold=threshold, p_supported=support,
            p_contradicted=probs[labels["contradiction"]], p_insufficient=probs[labels["neutral"]],
        )
