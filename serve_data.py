"""Practice data of the MLOps & LLMOps internship, Level 2 (CareerByteCode). Plain Python 3, nothing to install, offline.
Level 1 got a churn model and a FAQ bot into production. Level 2 runs them like a real team: model v2 runs in SHADOW next to
v1 on 14 days of live traffic, then as a CANARY; you watch skew, segments, SLOs, the bot's retrieval, its cost and its cache.
Made from the set number, so everyone with the same set gets the same rows."""
import json
import math
import os
import random

SHOPS = [("Anna Bakery", "Chennai", "bakery"), ("Kumar Mobiles", "Madurai", "phone shop"), ("Green Leaf Cafe", "Bengaluru", "cafe"),
         ("Sri Textiles", "Coimbatore", "clothes shop"), ("Book Nook", "Pune", "book shop"), ("Fresh Mart", "Hyderabad", "grocery"),
         ("Spark Electricals", "Kochi", "electrical shop"), ("Glow Salon", "Mumbai", "salon"), ("Fit Zone", "Delhi", "gym"),
         ("Paws Pet Store", "Jaipur", "pet shop"), ("Toy Planet", "Lucknow", "toy shop"), ("Sweet Spot", "Kolkata", "sweet shop"),
         ("Print Hub", "Ahmedabad", "print shop"), ("Cycle World", "Mysuru", "cycle shop"), ("Herbal Care", "Trichy", "pharmacy"),
         ("Pizza Corner", "Chandigarh", "pizza shop"), ("Shoe Box", "Indore", "shoe shop"), ("Craft Studio", "Goa", "art shop"),
         ("Tech Fix", "Vizag", "laptop repair"), ("Flower Bay", "Puducherry", "florist")]
FEATS = ["visits", "spend", "days_since", "complaints"]
PRICE = {"in": 0.4, "out": 1.2}          # practice price in rupees per 1,000 tokens
SLO = {"p95_ms": 120, "error_rate": 0.01}


def shop(s):
    s = max(1, min(20, int(s)))
    n, c, k = SHOPS[s - 1]
    r = random.Random(8100 + s)
    return {"set": s, "biz": n, "city": c, "kind": k, "skew_from": r.randint(7, 10), "v2_new_bias": r.choice([0.9, 1.2, 1.5]),
            "budget": r.choice([250, 300, 350])}


def _sig(z):
    return 1 / (1 + math.exp(-z))


def traffic(s):
    """14 days of churn predictions. p1 = model v1 (live), p2 = model v2 (shadow). label = what really happened (30 days later)."""
    A = shop(s); r = random.Random(8200 + A["set"]); out = []
    for i in range(1, 2001):
        day = 1 + (i - 1) * 14 // 2000
        seg = "new" if r.random() < 0.3 else "returning"
        v = r.randint(0, 20) if seg == "returning" else r.randint(0, 3)
        sp = round(r.uniform(100, 5000)); ds = r.randint(0, 60); c = r.choices([0, 1, 2, 3], [60, 25, 10, 5])[0]
        z = 0.4 - 0.22 * v - 0.0003 * sp + 0.06 * ds + 0.7 * c
        label = 1 if r.random() < _sig(z) else 0
        p1 = _sig(0.2 - 0.18 * v - 0.0002 * sp + 0.05 * ds + 0.5 * c + r.gauss(0, 0.9))
        p2 = _sig(0.4 - 0.22 * v - 0.0003 * sp + 0.06 * ds + 0.7 * c + r.gauss(0, 0.5) - (A["v2_new_bias"] if seg == "new" else 0))
        app = r.choice(["web", "android-3.1", "android-3.2"])
        sent_spend = sp * 100 if app == "android-3.2" and day >= A["skew_from"] else sp      # a new app sends paise, not rupees
        ms1 = round(r.lognormvariate(3.5, 0.35)); ms2 = round(r.lognormvariate(3.8, 0.4))
        err = 1 if r.random() < 0.004 else 0
        out.append({"id": f"R{i:04d}", "day": day, "segment": seg, "app": app, "visits": v, "spend": sent_spend, "days_since": ds,
                    "complaints": c, "p1": round(p1, 4), "p2": round(p2, 4), "ms1": ms1, "ms2": ms2, "error": err, "label": label})
    return out


def training_stats(s):
    """Mean and spread of every feature in the training data of v2 (the offline store)."""
    return {"visits": {"mean": 7.6, "sd": 6.4}, "spend": {"mean": 2550, "sd": 1414}, "days_since": {"mean": 30, "sd": 17.6},
            "complaints": {"mean": 0.6, "sd": 0.85}}


def scenarios(s):
    """Canary windows of past releases, each with the RIGHT decision a senior engineer took (for the Day 13 evaluation)."""
    r = random.Random(8300 + shop(s)["set"])
    base = lambda: {"requests": r.randint(900, 1200), "f1": round(r.uniform(0.70, 0.74), 3), "p95_ms": r.randint(60, 80), "errors": r.randint(0, 3)}
    out = []
    for name, change, right in (("better and fast", {"f1": +0.04}, "promote"), ("slow tail", {"p95_ms": +90}, "rollback"),
                                ("more errors", {"errors": +25}, "rollback"), ("too few requests", {"requests": "small"}, "hold"),
                                ("same quality", {"f1": 0.0}, "hold"), ("worse quality", {"f1": -0.05}, "rollback")):
        old = base(); new = dict(old)
        for k, v in change.items():
            if v == "small":
                new[k] = r.randint(80, 150)
            else:
                new[k] = round(old[k] + v, 3) if k == "f1" else old[k] + v
        if name == "same quality":
            new["f1"] = round(old["f1"] + r.choice([-0.005, 0.0, 0.005]), 3)
        out.append({"name": name, "old": old, "new": new, "right": right})
    return out


def docs(s):
    A = shop(s); b = A["biz"]
    return [{"id": "D1", "title": "Opening hours", "fact": "9 am to 9 pm", "text": f"{b} is open 9 am to 9 pm, Monday to Saturday."},
            {"id": "D2", "title": "Delivery", "fact": "3 days", "text": f"Home delivery in {A['city']} takes 3 days."},
            {"id": "D3", "title": "Returns", "fact": "7 days", "text": "You can return an item within 7 days with the bill."},
            {"id": "D4", "title": "Payments", "fact": "UPI, cards and cash", "text": "We take UPI, cards and cash."},
            {"id": "D5", "title": "Loyalty card", "fact": "1 point for every Rs 100", "text": "The loyalty card gives 1 point for every Rs 100."}]


def bot_log(s):
    """300 questions the FAQ bot answered this week: what it retrieved, what it said, tokens and time."""
    A = shop(s); r = random.Random(8400 + A["set"]); D = docs(s); out = []
    asks = {"D1": ["When do you open?", "what time do you open", "Opening hours?"], "D2": ["How long is delivery?", "delivery time?", "How many days for delivery"],
            "D3": ["Can I return this?", "return policy", "How do returns work?"], "D4": ["Do you take UPI?", "payment options", "Can I pay by card?"],
            "D5": ["How does the loyalty card work?", "loyalty points?", "What do I get with the loyalty card?"]}
    for i in range(1, 301):
        gold = r.choice(D); q = r.choice(asks[gold["id"]])
        hit = r.random() < 0.86
        got = [gold["id"]] + r.sample([d["id"] for d in D if d["id"] != gold["id"]], 2) if hit else r.sample([d["id"] for d in D if d["id"] != gold["id"]], 3)
        if hit:
            ans = gold["text"]
        else:
            ans = r.choice(["We are open all day, every day.", "Delivery takes 1 day.", "Returns are not possible.", "We take crypto too."])
        tin = r.randint(380, 520) + (300 if r.random() < 0.1 else 0); tout = r.randint(25, 60)
        out.append({"id": f"Q{i:03d}", "q": q, "gold": gold["id"], "retrieved": got, "answer": ans, "tokens_in": tin, "tokens_out": tout,
                    "ms": round(r.lognormvariate(6.6, 0.3))})
    return out


def write(s, root="."):
    """Saves data/traffic.json, data/bot_log.json, data/docs.json and data/scenarios.json once. Safe to call every day."""
    d = os.path.join(root, "data")
    if not os.path.exists(os.path.join(d, "traffic.json")):
        os.makedirs(d, exist_ok=True)
        for name, obj in (("traffic", traffic(s)), ("bot_log", bot_log(s)), ("docs", docs(s)), ("scenarios", scenarios(s)), ("training_stats", training_stats(s))):
            json.dump(obj, open(os.path.join(d, name + ".json"), "w", encoding="utf-8"), indent=1)
    return d
