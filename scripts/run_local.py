"""Run the local batch, editorial database, replay, and BI export."""
import argparse
import csv
import json
import sqlite3
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import joblib
from train_local import ROOT, model_text

SCHEMA = """
CREATE TABLE articles (
 id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL, subject TEXT NOT NULL,
 published_date TEXT, dataset_label INTEGER NOT NULL, partition TEXT NOT NULL
);
CREATE TABLE fact_checks (
 id TEXT PRIMARY KEY, claim TEXT NOT NULL, publisher TEXT NOT NULL,
 review_date TEXT, verdict TEXT, url TEXT NOT NULL
);
CREATE TABLE replay_events (
 article_id TEXT PRIMARY KEY REFERENCES articles(id), arrival_utc TEXT NOT NULL,
 prediction INTEGER NOT NULL, decision_score REAL NOT NULL
);
CREATE TABLE review_decisions (
 article_id TEXT PRIMARY KEY REFERENCES replay_events(article_id),
 decision TEXT NOT NULL CHECK(decision IN ('dismissed','escalated')),
 reviewed_utc TEXT NOT NULL
);
"""
EXPORTS = {
    "historical_subjects": """SELECT subject, dataset_label, COUNT(*) AS articles
        FROM articles WHERE partition <> 'replay' GROUP BY subject, dataset_label""",
    "replay_events": """SELECT e.*, a.title, a.subject, a.published_date, a.dataset_label,
        COALESCE(d.decision, CASE WHEN e.prediction=1 THEN 'pending' ELSE 'unflagged' END) AS review_status
        FROM replay_events e JOIN articles a ON a.id=e.article_id
        LEFT JOIN review_decisions d USING(article_id) ORDER BY arrival_utc,article_id""",
    "fact_checks": "SELECT * FROM fact_checks ORDER BY review_date,id",
    "replay_windows": """SELECT strftime('%Y-%m-%dT%H:', arrival_utc) ||
        printf('%02d:00Z', CAST(strftime('%M', arrival_utc) AS INTEGER)/5*5) AS window_utc,
        COUNT(*) AS articles, SUM(prediction) AS flagged
        FROM replay_events GROUP BY 1 ORDER BY 1""",
}

def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

def load_articles(prepared):
    manifest = {}
    with (prepared / "model_split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            manifest[row["file"], int(row["record"])] = row
    for name in ("True.csv", "Fake.csv"):
        with (ROOT / "data/raw" / name).open(newline="", encoding="utf-8-sig") as handle:
            for index, raw in enumerate(csv.DictReader(handle), 2):
                row = manifest.pop((name, index), None)
                if row:
                    yield {**raw, **row, "id": f"isot-{row['group_id']}"}
    if manifest:
        raise ValueError("The source CSVs do not match the model split manifest.")

def fact_checks(paths):
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, list):
            for record in data:
                url = record.get("fact_checking_article")
                claim = record.get("claim")
                if not url or not claim:
                    continue
                # Archived links embed the original review URL.
                original_url = url
                if urlsplit(url).hostname == "web.archive.org":
                    original_url = url.split("/", 5)[-1]
                publisher = urlsplit(original_url).hostname or "Unknown"
                # AVeriTeC supplies the claim date, which is distinct from the review date.
                yield (url + "|" + claim, claim, publisher, None, record.get("label"), url)
            continue
        if "claims" not in data and "nextPageToken" not in data and data:
            raise ValueError(f"Unexpected fact-check response in {path}")
        for claim in data.get("claims", []):
            for review in claim.get("claimReview", []):
                url = review.get("url")
                if url:
                    yield (url + "|" + claim.get("text", ""), claim.get("text", ""),
                           (review.get("publisher") or {}).get("name", ""),
                           review.get("reviewDate"), review.get("textualRating"), url)

def export_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)

def export_bi(db, target, prepared):
    target.mkdir(parents=True, exist_ok=True)
    for name, sql in EXPORTS.items():
        result = db.execute(sql)
        export_csv(target / f"{name}.csv", [item[0] for item in result.description], result)
    report = json.loads((prepared / "model_results.json").read_text())
    export_csv(target / "model_comparison.csv", ["model","macro_f1","false_positive_rate"],
               ((name, row["macro_f1"], row["false_positive_rate"]) for name,row in report["validation"].items()))
    export_csv(target / "test_confusion.csv", ["dataset_label","prediction","articles"],
               ((actual, predicted, n) for actual,row in enumerate(report["held_out_test"]["confusion_matrix"])
                for predicted,n in enumerate(row)))

def build(target, prepared, inputs, interval):
    target.mkdir(parents=True, exist_ok=True)
    draft = target / "editorial.build.sqlite"
    database = target / "editorial.sqlite"
    if draft.exists() or database.exists():
        raise FileExistsError(f"Use a fresh output folder to preserve review decisions: {target}")
    model = joblib.load(prepared / "winner.joblib")
    with sqlite3.connect(draft) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript(SCHEMA)
        replay = []
        def batch_rows():
            for article in load_articles(prepared):
                if article["split"] == "replay":
                    replay.append(article)
                yield (article["id"], article["title"], article["text"], article["subject"], article["published_date"] or None,
                       int(article["label"]), article["split"])
        db.executemany("INSERT INTO articles VALUES (?,?,?,?,?,?,?)", batch_rows())
        db.executemany("INSERT OR IGNORE INTO fact_checks VALUES (?,?,?,?,?,?)", fact_checks(inputs))
        db.commit()
        if Counter(a["label"] for a in replay) != {"0": 50, "1": 50}:
            raise ValueError("Expected 50 reserved articles per class.")
        import random
        random.Random(42).shuffle(replay)
        flagged = 0
        events_path = target / "replay_events.jsonl"
        with events_path.open("w", encoding="utf-8") as handle:
            for index, article in enumerate(replay, 1):
                features = [model_text(article, True)]
                margin = float(model.decision_function(features)[0])
                prediction = int(model.predict(features)[0])
                arrived = utc_now()
                flagged += prediction
                db.execute("INSERT INTO replay_events VALUES (?,?,?,?)",
                           (article["id"], arrived, prediction, margin))
                db.commit()
                event = {"article_id": article["id"], "title": article["title"], "subject": article["subject"],
                         "published_date": article["published_date"], "arrival_utc": arrived,
                         "prediction": prediction, "decision_score": margin, "mode": "historical_replay"}
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                handle.flush()
                if interval:
                    print(f"{index:3d}/100 | {article['id']} | {'flagged' if prediction else 'unflagged'}", flush=True)
                    if index < len(replay):
                        time.sleep(interval)
        export_bi(db, target / "bi", prepared)
        checks = db.execute("SELECT COUNT(*) FROM fact_checks").fetchone()[0]
    db.close()
    draft.replace(database)
    print(f"Replayed {len(replay)} articles, flagged {flagged}, imported {checks} published fact-checks.")
    if not checks:
        print("Fact-check export has headers only. Pass real API responses using --fact-check-json.")

def review(target, prepared, article_id, decision):
    database = target / "editorial.sqlite"
    if not database.is_file():
        raise FileNotFoundError(database)
    with sqlite3.connect(database) as db:
        db.execute("PRAGMA foreign_keys = ON")
        flagged = db.execute("SELECT prediction FROM replay_events WHERE article_id=?", (article_id,)).fetchone()
        if flagged != (1,):
            raise ValueError("Choose an article flagged for review.")
        db.execute("""INSERT INTO review_decisions VALUES (?,?,?)
            ON CONFLICT(article_id) DO UPDATE SET decision=excluded.decision,
            reviewed_utc=excluded.reviewed_utc""", (article_id, decision, utc_now()))
        db.commit()
        export_bi(db, target / "bi", prepared)
    db.close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"data/local")
    parser.add_argument("--fact-check-json", type=Path, action="append", default=[])
    parser.add_argument("--interval", type=float, default=0, help="Seconds between replay events")
    parser.add_argument("--review", nargs=2, metavar=("ARTICLE_ID","DECISION"))
    args = parser.parse_args()
    prepared = ROOT/"data/prepared"
    if args.interval < 0:
        parser.error("--interval must be non-negative")
    if args.review:
        if args.review[1] not in {"dismissed","escalated"}:
            parser.error("decision must be dismissed or escalated")
        review(args.output, prepared, *args.review)
    else:
        build(args.output, prepared, args.fact_check_json, args.interval)

if __name__ == "__main__":
    main()

