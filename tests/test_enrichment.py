import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from enrich_local import route, evidence_index
from replay_fabric import read_events


def read(name):
    with (ROOT/"data/enriched"/name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class EnrichmentChecks(unittest.TestCase):
    def test_review_routing_precedence(self):
        self.assertEqual(route(.1, .9, .8)[0], "Manual review")
        self.assertEqual(route(2, .9, .8)[0], "High priority")
        self.assertEqual(route(-2, .9, .8)[0], "Headline review")
        self.assertEqual(route(-2, .1, .8)[0], "Standard queue")

    def test_boundary_is_reviewed(self):
        self.assertEqual(route(-.8, .1, .8)[0], "Manual review")

    def test_partition_and_label_isolation(self):
        rows = read("review_queue.csv")
        self.assertEqual(len(rows), 38198)
        self.assertEqual(len({r['article_id'] for r in rows}), len(rows))
        self.assertEqual(sum(r['split']=='replay' for r in rows), 100)
        self.assertNotIn('dataset_label', rows[0])
        self.assertNotIn('label', rows[0])

    def test_evidence_is_candidate_only(self):
        queue = {r['article_id']:r for r in read('review_queue.csv')}
        counts = {}
        for row in read('evidence_candidates.csv'):
            self.assertIn(row['article_id'],queue)
            self.assertGreaterEqual(float(row['similarity']), .20)
            self.assertLessEqual(float(row['similarity']), 1.000001)
            self.assertIn('verify', row['match_status'])
            self.assertTrue(row['url'].startswith(('http://','https://')))
            counts[row['article_id']]=counts.get(row['article_id'],0)+1
        for key, row in queue.items():
            self.assertEqual(int(row['candidate_count']),counts.get(key,0))
            self.assertLessEqual(counts.get(key,0),3)

    def test_exact_claim_retrieval(self):
        records, vectorizer, matrix = evidence_index()
        for index in [0,100,490]:
            scores=(vectorizer.transform([records[index]['claim']])@matrix.T).toarray()[0]
            self.assertGreater(scores[index], .999)
            self.assertGreaterEqual(scores[index], max(scores)-1e-8)

    def test_scores_are_finite_and_policy_reproducible(self):
        import math
        audit=json.loads((ROOT/'data/enriched/enrichment_audit.json').read_text())
        for row in read('review_queue.csv'):
            margin=float(row['decision_score']); score=float(row['clickbait_score'])
            self.assertTrue(math.isfinite(margin))
            self.assertTrue(0 <= score <= 1)
            self.assertEqual(row['priority'], route(margin,score,audit['uncertainty_margin'])[0])

    def test_replay_rejects_labels(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'bad.jsonl'
            path.write_text(json.dumps({'article_id':'a','mode':'historical_replay','prediction':1,
                                        'dataset_label':1}))
            with self.assertRaises(ValueError):
                read_events(path)


if __name__ == '__main__':
    unittest.main()
