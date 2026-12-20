"""Query and record editorial decisions in the enriched local review queue."""
import argparse
import csv
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from prepare import ROOT

DB = ROOT / "data/enriched/editorial.sqlite"


def sync():
    with closing(sqlite3.connect(DB)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS queue (article_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS decisions (
            article_id TEXT PRIMARY KEY REFERENCES queue(article_id),
            decision TEXT NOT NULL CHECK(decision IN ('escalated','dismissed','evidence_checked')),
            reviewed_utc TEXT NOT NULL)""")
        with (DB.parent / "review_queue.csv").open(newline="", encoding="utf-8") as handle:
            db.executemany("""INSERT INTO queue VALUES (?,?)
                ON CONFLICT(article_id) DO UPDATE SET payload=excluded.payload""",
                           ((row["article_id"], json.dumps(row)) for row in csv.DictReader(handle)))
        db.commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--priority", choices=["High priority","Manual review","Headline review","Standard queue"])
    parser.add_argument("--evidence", choices=["found", "missing"])
    parser.add_argument("--query", default="", help="Search article titles")
    parser.add_argument("--min-clickbait", type=float, default=0)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--article", help="Inspect one article and its candidate claims")
    parser.add_argument("--decision", nargs=2, metavar=("ARTICLE_ID","DECISION"))
    args = parser.parse_args()
    if not 0 <= args.min_clickbait <= 1 or not 1 <= args.limit <= 100:
        parser.error("Use a clickbait threshold between 0 and 1 and a limit from 1 to 100")
    sync()
    with closing(sqlite3.connect(DB)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        if args.decision:
            article, decision = args.decision
            if decision not in ("escalated", "dismissed", "evidence_checked"):
                parser.error("Choose escalated, dismissed, or evidence_checked")
            if not db.execute("SELECT 1 FROM queue WHERE article_id=?", (article,)).fetchone():
                parser.error("Unknown article ID")
            db.execute("""INSERT INTO decisions VALUES (?,?,?)
                ON CONFLICT(article_id) DO UPDATE SET decision=excluded.decision,
                reviewed_utc=excluded.reviewed_utc""",
                       (article, decision, datetime.now(timezone.utc).isoformat()))
            db.commit()
        query = """SELECT q.payload, d.decision FROM queue q
            LEFT JOIN decisions d USING(article_id)"""
        rows = []
        for payload, decision in db.execute(query):
            row = json.loads(payload)
            row["review_status"] = decision or "Pending"
            rows.append(row)
        target = DB.parent / "review_queue.csv"
        temp = target.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(target)
        selected = [row for row in rows
                    if (not args.priority or row["priority"] == args.priority)
                    and args.query.casefold() in row["title"].casefold()
                    and float(row["clickbait_score"]) >= args.min_clickbait
                    and (not args.evidence or (int(row['candidate_count'])>0)==(args.evidence=='found'))]
        if args.article:
            match=next((row for row in rows if row['article_id']==args.article),None)
            if match is None: parser.error("Unknown article ID")
            with (DB.parent/'evidence_candidates.csv').open(newline='',encoding='utf-8') as handle:
                candidates=[r for r in csv.DictReader(handle) if r['article_id']==args.article]
            print(json.dumps({'article':match,'evidence_candidates':candidates,
                              'instruction':'Check the exact claim, entities, dates and original review before deciding.'},
                             indent=2,ensure_ascii=False))
            return
        print(f"Matched {len(selected):,} articles; showing up to {args.limit}.")
        print(json.dumps([{"id":r["article_id"],"title":r["title"],"priority":r["priority"],
                           "evidence_status":r["evidence_status"],"review_status":r["review_status"]}
                          for r in selected[:args.limit]],indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
