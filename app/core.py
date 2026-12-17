"""The core of the canary decision app: the release rules of your Level 2 work in plain Python. Safety first (SLO time), then
enough traffic (a few errors in a tiny window say little), then errors, then quality. sample() uses past canaries of your shop. No web code here."""
import serve_data as DD

from app.my_set import SET   # Day 1 writes app/my_set.py with your set number;      # your set number: the shop whose past canaries sample() uses
TITLE = "Canary decision"
MIN_REQUESTS = 500
FIELDS = {"requests": {"type": "int", "min": 0, "max": 10_000_000}, "old_f1": {"type": "float", "min": 0.0, "max": 1.0},
          "new_f1": {"type": "float", "min": 0.0, "max": 1.0}, "old_p95_ms": {"type": "int", "min": 0, "max": 600000},
          "new_p95_ms": {"type": "int", "min": 0, "max": 600000}, "new_errors": {"type": "int", "min": 0, "max": 10_000_000}}


def predict(x):
    """x = the canary window. Returns label (promote / hold / rollback), score (0-100) and the why."""
    slo = DD.SLO; n = max(1, x["requests"]); gain = round(x["new_f1"] - x["old_f1"], 3)
    if x["new_p95_ms"] > slo["p95_ms"] or x["new_p95_ms"] >= x["old_p95_ms"] + 50:
        return {"label": "rollback", "score": 95, "why": [f"p95 {x['new_p95_ms']} ms (old {x['old_p95_ms']} ms, SLO {slo['p95_ms']} ms)"]}
    if x["requests"] < MIN_REQUESTS:
        return {"label": "hold", "score": 50, "why": [f"only {x['requests']} requests: wait for {MIN_REQUESTS}"]}
    if x["new_errors"] / n > slo["error_rate"]:
        return {"label": "rollback", "score": 95, "why": [f"errors {100 * x['new_errors'] / n:.1f}% over the {100 * slo['error_rate']:.0f}% SLO"]}
    if gain <= -0.02:
        return {"label": "rollback", "score": 85, "why": [f"F1 dropped {gain:+.3f}"]}
    if gain >= 0.02:
        return {"label": "promote", "score": 85, "why": [f"F1 {gain:+.3f}, inside the SLO"]}
    return {"label": "hold", "score": 60, "why": [f"F1 {gain:+.3f} is no real change: keep the old model"]}


def as_input(sc):
    return {"requests": sc["new"]["requests"], "old_f1": sc["old"]["f1"], "new_f1": sc["new"]["f1"], "old_p95_ms": sc["old"]["p95_ms"],
            "new_p95_ms": sc["new"]["p95_ms"], "new_errors": sc["new"]["errors"]}


def sample(s, k):
    """A past canary window of set s."""
    return as_input(DD.scenarios(s)[k % 6])


CASES = [   # 8 canary windows a senior engineer checked
    ({"requests": 1100, "old_f1": 0.71, "new_f1": 0.75, "old_p95_ms": 70, "new_p95_ms": 72, "new_errors": 2}, "promote"),
    ({"requests": 1500, "old_f1": 0.70, "new_f1": 0.73, "old_p95_ms": 65, "new_p95_ms": 66, "new_errors": 1}, "promote"),
    ({"requests": 1000, "old_f1": 0.72, "new_f1": 0.76, "old_p95_ms": 75, "new_p95_ms": 160, "new_errors": 1}, "rollback"),
    ({"requests": 1200, "old_f1": 0.72, "new_f1": 0.74, "old_p95_ms": 70, "new_p95_ms": 71, "new_errors": 30}, "rollback"),
    ({"requests": 1000, "old_f1": 0.73, "new_f1": 0.68, "old_p95_ms": 70, "new_p95_ms": 70, "new_errors": 0}, "rollback"),
    ({"requests": 120, "old_f1": 0.71, "new_f1": 0.78, "old_p95_ms": 70, "new_p95_ms": 70, "new_errors": 0}, "hold"),
    ({"requests": 1000, "old_f1": 0.72, "new_f1": 0.725, "old_p95_ms": 70, "new_p95_ms": 71, "new_errors": 1}, "hold"),
    ({"requests": 900, "old_f1": 0.70, "new_f1": 0.695, "old_p95_ms": 62, "new_p95_ms": 64, "new_errors": 2}, "hold"),
]
