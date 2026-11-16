import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def run(data_path, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    summary = {
        "rows": int(len(df)), "columns": int(len(df.columns)),
        "missing_values": {k:int(v) for k,v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "mean_response_time_ms": round(float(df["response_time_ms"].mean()), 2),
        "median_response_time_ms": round(float(df["response_time_ms"].median()), 2),
        "mean_satisfaction": round(float(df["satisfaction_score"].mean()), 3),
        "escalation_rate": round(float(df["escalated"].mean()), 4),
        "intent_counts": {str(k):int(v) for k,v in df["intent"].value_counts().items()}
    }
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    plots = [
        ("intent_distribution.png", df["intent"].value_counts().sort_values(), "Support turns by intent", "Count", "barh"),
        ("response_time_histogram.png", df["response_time_ms"], "Response time distribution", "Milliseconds", "hist"),
        ("satisfaction_distribution.png", df["satisfaction_score"].value_counts().sort_index(), "Satisfaction score distribution", "Count", "bar"),
        ("escalation_by_intent.png", df.groupby("intent")["escalated"].mean().sort_values(), "Escalation rate by intent", "Escalation rate", "bar")
    ]
    for name, series, title, ylabel, kind in plots:
        fig, ax = plt.subplots(figsize=(8,5))
        if kind == "hist": ax.hist(series, bins=20); ax.set_xlabel(ylabel)
        elif kind == "barh": series.plot(kind="barh", ax=ax); ax.set_xlabel(ylabel)
        else: series.plot(kind="bar", ax=ax); ax.set_ylabel(ylabel)
        ax.set_title(title); fig.tight_layout(); fig.savefig(out/name, dpi=140); plt.close(fig)
    return summary

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data", default="data/dataset_cleaned.csv"); p.add_argument("--out", default="reports/eda")
    a=p.parse_args(); print(json.dumps(run(a.data,a.out), indent=2))
