import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chatbot import SupportChatbot

df = pd.read_csv(ROOT / "data" / "dataset_cleaned.csv")
bot = SupportChatbot()
cases = [
    ("Where is my order tracking?", "shipping"),
    ("Why was I charged twice?", "billing"),
    ("How do I reset my password?", "account"),
    ("The app is not working", "technical"),
    ("I want to make a complaint", "complaint"),
]
results = []
for query, expected in cases:
    intent = bot.detect_intent(query)
    faq, score = bot.retrieve_faq(query, intent)
    results.append({
        "query": query,
        "expected_intent": expected,
        "predicted_intent": intent,
        "match": intent == expected,
        "retrieved_faq": (
            str(faq[bot.question_column]) if faq is not None else None
        ),
        "retrieval_score": round(score, 3),
    })
out = {
    "dataset_rows": len(df),
    "dataset_columns": len(df.columns),
    "dataset_mean_response_time_ms": round(
        df.response_time_ms.mean(), 2
    ),
    "dataset_mean_satisfaction": round(
        df.satisfaction_score.mean(), 3
    ),
    "dataset_escalation_rate": round(df.escalated.mean(), 3),
    "rule_demo_cases": results,
    "rule_demo_match_rate": (
        sum(item["match"] for item in results) / len(results)
    ),
}
print(json.dumps(out, indent=2))
