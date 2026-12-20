"""Clean ISOT, group similar articles, and compare local classifiers."""
import csv
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from prepare import ROOT, SEED, normalize

WIRE = re.compile(r"^.{0,110}?\(\s*Reuters\s*\)\s*(?:[-–—]\s*)?", re.I)
REUTERS = re.compile(r"\bReuters\b", re.I)

def model_text(row, mask):
    body = row["text"]
    title = row["title"]
    if mask:
        body = REUTERS.sub("", WIRE.sub("", body))
        title = REUTERS.sub("", title)
    return title + "\n" + body

def load_rows():
    rows, blank, invalid_dates = [], Counter(), Counter()
    for name, label in (("True.csv", 0), ("Fake.csv", 1)):
        with (ROOT / "data/raw" / name).open(encoding="utf-8-sig", newline="") as handle:
            for number, row in enumerate(csv.DictReader(handle), 2):
                if not normalize(row["text"]):
                    blank[name] += 1
                    continue
                published = None
                for fmt in ("%B %d, %Y", "%b %d, %Y", "%d-%b-%y", "%Y-%m-%d"):
                    try:
                        published = datetime.strptime(row["date"].strip(), fmt).date().isoformat()
                        break
                    except ValueError:
                        continue
                invalid_dates[name] += published is None
                rows.append({**row, "file": name, "record": number, "label": label,
                             "published_date": published})
    return rows, {"blank_bodies_excluded": dict(blank), "unparsed_dates": dict(invalid_dates)}

def shingles(text):
    tokens = normalize(text).split()
    return {zlib.crc32(" ".join(tokens[i:i+4]).encode()) for i in range(len(tokens)-3)}

def group_rows(rows):
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    exact, buckets = {}, defaultdict(list)
    signatures = []
    near_matches = 0
    for i, row in enumerate(rows):
        for field in ("title", "text"):
            value = normalize(row[field])
            if value:
                parent[root(i)] = root(exact.setdefault((field, value), i))
        grams = shingles(model_text(row, True))
        signatures.append(grams)
        if len(grams) < 12:
            continue
        candidates = Counter()
        for key in sorted(grams)[:8]:
            candidates.update(buckets[key])
            buckets[key].append(i)
        for j, hits in candidates.items():
            if hits < 2 or root(i) == root(j):
                continue
            other = signatures[j]
            if min(len(grams),len(other)) < .8 * max(len(grams),len(other)):
                continue
            overlap = len(grams & other)
            if overlap >= .8 * (len(grams) + len(other) - overlap):
                parent[root(i)] = root(j)
                near_matches += 1
        if i and i % 10000 == 0:
            print(f"Compared duplicate candidates for {i:,} articles", flush=True)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    return groups, near_matches

def partition(groups):
    pools = defaultdict(list)
    conflicts = removed = 0
    for group_id, group in sorted(groups.items()):
        if len({r["label"] for r in group}) != 1:
            conflicts += len(group)
            continue
        chosen = next((r for r in group if r["published_date"]), group[0])
        pools[chosen["label"]].append({**chosen, "group_id": group_id, "group_size": len(group)})
        removed += len(group) - 1
    result = defaultdict(list)
    rng = random.Random(SEED)
    for label, rows in sorted(pools.items()):
        rng.shuffle(rows)
        replay = [r for r in rows if r["published_date"]][:50]
        assert len(replay) == 50
        reserved = {r["group_id"] for r in replay}
        rest = [r for r in rows if r["group_id"] not in reserved]
        n_test = round(len(rest) * .15)
        n_val = round(len(rest) * .15)
        for split, sample in (("replay", replay), ("test", rest[:n_test]),
                              ("validation", rest[n_test:n_test+n_val]), ("train", rest[n_test+n_val:])):
            result[split].extend(sample)
    return result, conflicts, removed

def evaluate(labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0,1]).ravel()
    return {"macro_f1": f1_score(labels, predictions, average="macro"),
            "false_positive_rate": float(fp/(fp+tn)),
            "confusion_matrix": [[int(tn),int(fp)],[int(fn),int(tp)]]}

def main():
    rows, audit = load_rows()
    groups, near = group_rows(rows)
    del rows
    splits, conflicts, removed = partition(groups)
    del groups
    audit.update(near_duplicate_group_merges=near, conflicting_rows_excluded=conflicts,
                 redundant_rows_excluded=removed,
                 splits={key: dict(Counter(r["label"] for r in val)) for key,val in splits.items()})
    print(json.dumps(audit), flush=True)
    output = ROOT / "data" / "prepared"
    output.mkdir(parents=True, exist_ok=True)
    fields = ["file","record","label","group_id","group_size","published_date","split"]
    with (output/"model_split_manifest.csv").open("w",encoding="utf-8",newline="") as handle:
        writer = csv.DictWriter(handle,fields,extrasaction="ignore")
        writer.writeheader()
        for key, articles in splits.items():
            writer.writerows({**r,"split":key} for r in articles)
    train, val, test = (splits[key] for key in ("train","validation","test"))
    labels = lambda sample: [r["label"] for r in sample]
    baseline = DummyClassifier(strategy="most_frequent").fit([[0]]*len(train), labels(train))
    results = {"majority_baseline": evaluate(labels(val),baseline.predict([[0]]*len(val)))}
    candidates = {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(max_iter=300,random_state=SEED),
        "linear_svm": LinearSVC(random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=80,max_depth=22,n_jobs=4,random_state=SEED),
    }
    best, winner = None, None
    for name, model in candidates.items():
        print(f"Training {name}",flush=True)
        pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=50000,
                                                  strip_accents="unicode"),model)
        pipeline.fit([model_text(r,True) for r in train],labels(train))
        scores = evaluate(labels(val),pipeline.predict([model_text(r,True) for r in val]))
        results[name] = scores
        print(f"{name}: {scores}",flush=True)
        if best is None or (scores["macro_f1"],-scores["false_positive_rate"]) > (
                results[best]["macro_f1"],-results[best]["false_positive_rate"]):
            best,winner = name,pipeline
    from sklearn.base import clone
    unmasked = clone(winner)
    unmasked.fit([model_text(r,False) for r in train], labels(train))
    source_cue_check = evaluate(labels(val),unmasked.predict([model_text(r,False) for r in val]))
    predictions = winner.predict([model_text(r,True) for r in test])
    report = {"audit":audit,"validation":results,"winner":best,
              "unmasked_winner_validation":source_cue_check,
              "held_out_test":evaluate(labels(test),predictions),"sklearn_version":sklearn.__version__}
    joblib.dump(winner,output/"winner.joblib",compress=3)
    with (output/"test_predictions.csv").open("w",encoding="utf-8",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_file","csv_record_number","label","prediction"])
        writer.writerows((r["file"],r["record"],r["label"],int(p)) for r,p in zip(test,predictions))
    (output/"model_results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)

if __name__ == "__main__":
    main()
