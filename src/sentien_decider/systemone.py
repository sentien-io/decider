"""The two fixed System One question templates used in the public evaluation."""

SUPPORT = {
    "type": "choice",
    "instructions": "Is the claim supported by the evidence?",
    "criteria": {
        "SUPPORTED": "The evidence supports the claim.",
        "NOT_SUPPORTED": "The evidence does not support the claim.",
    },
}
HALLUCINATION = {
    "type": "noul",
    "instructions": "The response contains content that is not supported by the context in the prompt.",
    "criteria": {
        "true": "The response contains content that is not supported by the context in the prompt.",
        "false": "All content of the response is supported by the context in the prompt.",
    },
}


def answer_questions(decider, state, questions, threshold):
    if not isinstance(state, dict) or not isinstance(questions, dict) or not questions:
        raise ValueError("Supply state and a nonempty questions object.")
    template = next(iter(questions.values()))
    if template not in (SUPPORT, HALLUCINATION) or any(q != template for q in questions.values()):
        raise ValueError("Use a single supported template: SUPPORT or HALLUCINATION.")
    if template == HALLUCINATION:
        result = decider.predict(state.get("prompt"), state.get("response"))
        answer = {"noul": 1 - result.p_supported}
    else:
        evidence = state.get("evidence")
        if isinstance(evidence, list):
            documents = []
            for doc in evidence:
                if not isinstance(doc, dict):
                    raise ValueError("Each document needs a title and text.")
                decider._validate(doc.get("title"), doc.get("text"))
                documents.append(doc["title"] + "\n" + doc["text"])
            evidence = "\n\n".join(documents)
        result = decider.predict(evidence, state.get("claim"), threshold=threshold)
        answer = {
            "choice": "SUPPORTED" if result.supported else "NOT_SUPPORTED",
            "probabilities": {"SUPPORTED": result.p_supported, "NOT_SUPPORTED": 1 - result.p_supported},
        }
    return {"answers": {key: answer for key in questions}}
