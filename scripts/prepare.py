"""Audit the original ISOT files and create a reproducible split manifest."""
import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

def normalize(value):
    return re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def main():
    rows = []
    audit = {}
    for label, name in (("real", "True.csv"), ("fake", "Fake.csv")):
        stats = Counter()
        with (ROOT / "data/raw" / name).open(encoding="utf-8-sig", newline="") as handle:
            for row_number, record in enumerate(csv.DictReader(handle), start=2):
                stats["rows"] += 1
                title, body = normalize(record["title"]), normalize(record["text"])
                stats["blank_title"] += not title
                stats["blank_body"] += not body
                stats["reuters_marker"] += bool(re.search(r"\(\s*reuters\s*\)", record["text"], re.I))
                stats["date_not_iso"] += not bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", record["date"].strip()))
                rows.append((name, row_number, label, title, body))
        audit[label] = dict(stats)

    parents = list(range(len(rows)))
    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, (_, _, _, title, body) in enumerate(rows):
        for kind, value in (("title", title), ("body", body)):
            if value:
                key = kind, value
                parents[root(index)] = root(seen.setdefault(key, index))

    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[root(index)].append(index)
    rng = random.Random(SEED)
    pools = defaultdict(list)
    assignments = {}
    audit["exact_match_groups"] = sum(len(group) > 1 for group in groups.values())
    audit["mixed_label_groups"] = 0
    for group_id, indices in sorted(groups.items()):
        labels = {rows[index][2] for index in indices}
        if len(labels) > 1:
            audit["mixed_label_groups"] += 1
            assignments[group_id] = "quarantine"
        else:
            pools[labels.pop()].append(group_id)
    for label, ids in sorted(pools.items()):
        rng.shuffle(ids)
        eligible = [i for i in ids if len(groups[i]) == 1 and all(rows[i][3:])]
        if len(eligible) < 50:
            raise ValueError(f"Not enough distinct complete articles for replay: {label}")
        replay = set(eligible[:50])
        for group_id in ids:
            if group_id in replay:
                assignments[group_id] = "replay"
            else:
                draw = rng.random()
                assignments[group_id] = "test" if draw < .15 else "validation" if draw < .30 else "train"

    dest = ROOT / "data" / "prepared"
    dest.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    with (dest / "split_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_file", "csv_record_number", "label", "group_id", "split"])
        for index, (name, number, label, title, body) in enumerate(rows):
            group_id = root(index)
            split = assignments[group_id]
            counts[split][label] += 1
            writer.writerow([name, number, label, group_id, split])
    audit["splits"] = {key: dict(value) for key, value in sorted(counts.items())}
    assert counts["replay"] == {"real": 50, "fake": 50}
    assert sum(sum(c.values()) for c in counts.values()) == len(rows)
    report = json.dumps(audit, indent=2)
    (dest / "audit.json").write_text(report + "\n", encoding="utf-8")
    print(report)

if __name__ == "__main__":
    main()
