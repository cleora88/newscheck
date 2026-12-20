"""Train clickbait scoring and build traceable editorial review exports locally."""
import csv
import gzip
import hashlib
import json
from functools import lru_cache
from collections import Counter, defaultdict
from datetime import datetime

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from prepare import ROOT, normalize
from run_local import export_csv, load_articles
from train_local import model_text

OUTPUT = ROOT / "data/enriched"


def write_rows(name, rows, fields=None):
    export_csv(OUTPUT / name, fields or list(rows[0]),
               ([row.get(key, "") for key in (fields or list(rows[0]))] for row in rows))


def train_clickbait(articles):
    groups = defaultdict(set)
    raw_counts = {}
    for label, filename in ((1, "clickbait_data.gz"), (0, "non_clickbait_data.gz")):
        with gzip.open(ROOT / "data/clickbait" / filename, "rt", encoding="utf-8") as handle:
            headlines = [normalize(line) for line in handle if normalize(line)]
        raw_counts[str(label)] = len(headlines)
        for headline in headlines:
            groups[headline].add(label)
    # Exclude exact headline overlap with every ISOT partition from this auxiliary model.
    isot_titles = {normalize(row["title"]) for row in articles}
    unique = sorted((text, next(iter(labels))) for text, labels in groups.items()
                    if len(labels) == 1 and text not in isot_titles)
    text, labels = zip(*unique)
    train_x, held_x, train_y, held_y = train_test_split(
        text, labels, test_size=0.30, random_state=42, stratify=labels)
    val_x, test_x, val_y, test_y = train_test_split(
        held_x, held_y, test_size=0.5, random_state=42, stratify=held_y)
    pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000),
                             LogisticRegression(max_iter=300, random_state=42))
    pipeline.fit(train_x, train_y)
    summary = {"raw_nonblank_counts": raw_counts,
               "cross_label_headlines_excluded": sum(len(labels) > 1 for labels in groups.values()),
               "isot_overlap_excluded": sum(title in groups for title in isot_titles),
               "train_counts": dict(Counter(map(str, train_y))),
               "validation_macro_f1": f1_score(val_y, pipeline.predict(val_x), average="macro"),
               "test_macro_f1": f1_score(test_y, pipeline.predict(test_x), average="macro"),
               "threshold": 0.5,
               "limitation": "Publisher-selected headline benchmark; transfer to ISOT requires manual assessment."}
    joblib.dump(pipeline, OUTPUT / "clickbait.joblib", compress=3)
    return pipeline, summary


@lru_cache(maxsize=1)
def evidence_index():
    records = []
    seen = set()
    raw = json.loads((ROOT / "data/fact-checks/averitec-dev.json").read_text(encoding="utf-8"))
    for item in raw:
        key = item["fact_checking_article"] + "|" + item["claim"]
        if key in seen:
            continue
        seen.add(key)
        try:
            claim_date = datetime.strptime(item["claim_date"], "%d-%m-%Y").date().isoformat()
        except (TypeError, ValueError):
            claim_date = ""
        records.append({"evidence_id": hashlib.sha256(key.encode()).hexdigest()[:24],
                        "claim": item["claim"], "claim_date": claim_date,
                        "verdict": item["label"], "url": item["fact_checking_article"]})
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    matrix = vectorizer.fit_transform([row["claim"] for row in records])
    return records, vectorizer, matrix


def route(margin, clickbait, uncertainty):
    if abs(margin) <= uncertainty:
        return "Manual review", "Model score close to decision boundary", "#B36B00"
    if margin > 0:
        return "High priority", "Credibility model flag", "#A33A39"
    if clickbait >= 0.5:
        return "Headline review", "Clickbait model flag", "#70549A"
    return "Standard queue", "No model review trigger", "#397078"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    articles = list(load_articles(ROOT / "data/prepared"))
    print("Training separate clickbait classifier", flush=True)
    clickbait, summary = train_clickbait(articles)
    model = joblib.load(ROOT / "data/prepared/winner.joblib")
    inputs = [model_text(row, True) for row in articles]
    print("Scoring cleaned articles and ranking archived evidence candidates", flush=True)
    margins = model.decision_function(inputs)
    headline_scores = clickbait.predict_proba([normalize(row["title"]) for row in articles])[:, 1]
    validation_margins = [abs(float(score)) for row, score in zip(articles, margins)
                          if row["split"] == "validation"]
    uncertainty = float(np.quantile(validation_margins, 0.15))
    records, search, evidence = evidence_index()
    similarities = search.transform([row["title"] for row in articles]) @ evidence.T
    candidates, queue = [], []
    for i, (row, margin, click_score) in enumerate(zip(articles, margins, headline_scores)):
        scores = similarities.getrow(i)
        top = sorted(zip(scores.indices, scores.data), key=lambda pair: (-pair[1], pair[0]))[:3]
        matches = [(index, float(score)) for index, score in top if score >= 0.20]
        for rank, (index, score) in enumerate(matches, 1):
            candidates.append({"article_id": row["id"], "rank": rank,
                               "similarity": score, **records[index],
                               "match_status": "Candidate - verify claim and date"})
        priority, reason, color = route(float(margin), float(click_score), uncertainty)
        queue.append({"article_id": row["id"], "title": row["title"],
                      "excerpt": row["text"][:700], "split": row["split"],
                      "published_date": row["published_date"], "decision_score": float(margin),
                      "prediction": int(margin > 0), "clickbait_score": float(click_score),
                      "clickbait_status": "Flagged headline" if click_score >= .5 else "Unflagged headline",
                      "priority": priority, "reason": reason, "priority_color": color,
                      "evidence_status": "Candidate found" if matches else "No candidate in archive",
                      "candidate_count": len(matches), "review_status": "Pending",
                      "evidence_url": records[matches[0][0]]["url"] if matches else ""})
    write_rows("review_queue.csv", queue)
    write_rows("evidence_candidates.csv", candidates,
               ["article_id", "rank", "similarity", "evidence_id", "claim", "claim_date",
                "verdict", "url", "match_status"])
    write_rows("evidence_archive.csv", records)
    # Include raw record numbers for deterministic Spark joins despite multiline article bodies.
    bronze = []
    for filename, label in (("True.csv", 0), ("Fake.csv", 1)):
        with (ROOT / "data/raw" / filename).open(encoding="utf-8-sig", newline="") as handle:
            for number, row in enumerate(csv.DictReader(handle), 2):
                bronze.append({"source_file": filename, "source_record": number,
                               "dataset_label": label, **row})
    # Both representations are reproducible; the gzip file is the Spark upload input.
    with (OUTPUT / "bronze_articles.jsonl").open("w", encoding="utf-8") as handle, \
            gzip.open(OUTPUT / "bronze_articles.jsonl.gz", "wt", encoding="utf-8") as compressed:
        for row in bronze:
            line=json.dumps(row, ensure_ascii=False) + "\n"
            handle.write(line)
            compressed.write(line)
    summary.update({"uncertainty_margin": uncertainty,
                    "uncertainty_rule": "15th percentile of absolute validation SVM margins; review workload policy, not calibrated probability",
                    "candidate_similarity_threshold": 0.20,
                    "evidence_rule": "Top 3 lexical matches in 491-record archive; candidates require human verification",
                    "queue_counts": dict(Counter(row["priority"] for row in queue)),
                    "evidence_counts": dict(Counter(row["evidence_status"] for row in queue))})
    (OUTPUT / "enrichment_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
