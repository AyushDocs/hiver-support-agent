"""Evaluate the agent against the human-labeled golden subset (independent ground truth).

Usage:
    python scripts/eval_human.py --engine tfidf
"""
import argparse
import json
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from agent import Agent  # noqa: E402


def bootstrap_ci(values, fn, n=2000, seed=42, alpha=0.05):
    rnd = random.Random(seed)
    vals = list(values)
    stats = []
    for _ in range(n):
        sample = [vals[rnd.randrange(len(vals))] for _ in range(len(vals))]
        stats.append(fn(sample))
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="tfidf", choices=["tfidf", "w2v"])
    ap.add_argument("--csv", default="data/processed/golden_hand.csv")
    args = ap.parse_args()

    ag = Agent(engine=args.engine)
    hand = pd.read_csv(args.csv)
    rows = []
    for _, r in hand.iterrows():
        res = ag.respond(str(r["text"]), author_id=str(r["author_id"]) if pd.notna(r["author_id"]) else None)
        rows.append({
            "gold_intent": str(r["hand_intent"]).strip().lower(),
            "pred_intent": str(res["pred_intent"]).strip().lower(),
            "gold_route": str(r["hand_route"]).strip().lower(),
            "pred_route": str(res["route"]).strip().lower(),
        })
    df = pd.DataFrame(rows)
    intent = (df.gold_intent == df.pred_intent).astype(int).tolist()
    route = (df.gold_route == df.pred_route).astype(int).tolist()
    maj_route = df["gold_route"].mode()[0]
    maj_intent = df.loc[df.gold_intent != "other", "gold_intent"].mode()[0]

    report = {
        "n": len(df),
        "engine": args.engine,
        "intent_accuracy": round(float(np.mean(intent)), 4),
        "intent_accuracy_95ci": [round(x, 4) for x in bootstrap_ci(intent, lambda s: sum(s) / len(s))],
        "routing_accuracy": round(float(np.mean(route)), 4),
        "routing_accuracy_95ci": [round(x, 4) for x in bootstrap_ci(route, lambda s: sum(s) / len(s))],
        "baseline_majority_route": {"label": maj_route, "accuracy": round(float((df.gold_route == maj_route).mean()), 4)},
        "baseline_majority_intent_excl_other": {"label": maj_intent, "accuracy": round(float((df.gold_intent == maj_intent).mean()), 4)},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
