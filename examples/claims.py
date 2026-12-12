"""Run with python examples/claims.py after installing sentien-decider."""

import json

from sentien_decider import Decider, HALLUCINATION, SUPPORT

policy = (
    "Unopened items can be returned within 30 days of delivery. "
    "Final sale items cannot be returned."
)
claims = [
    "Customers can return unopened items within 30 days.",
    "Final sale items are eligible for returns.",
    "Returns require a receipt.",
]

model = Decider(variant="small")
print(model.predict(policy, claims[0]).to_json())

results = model.predict_batch([(policy, claim) for claim in claims], batch_size=16)
for claim, result in zip(claims, results, strict=True):
    print(json.dumps({"claim": claim, **result.to_dict()}))

print(json.dumps(model.systemone(
    state={"evidence": policy, "claim": claims[1]},
    questions={"return_allowed": SUPPORT},
)))
print(json.dumps(model.systemone(
    state={"prompt": policy, "response": claims[2]},
    questions={"unsupported": HALLUCINATION},
)))
