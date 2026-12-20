"""Enrich curated exports while preserving original raw data and editorial decisions."""
import csv
from collections import Counter
from run_local import load_articles,export_csv
from prepare import ROOT
from topics import topic_annotation


def main():
    annotations={r['id']:topic_annotation(r['title'],r['text']) for r in load_articles(ROOT/'data/prepared')}
    path=ROOT/'data/enriched/review_queue.csv'
    with path.open(encoding='utf-8',newline='') as handle:rows=list(csv.DictReader(handle))
    for row in rows:row.update(annotations[row['article_id']])
    export_csv(path,list(rows[0]),([r[k] for k in rows[0]] for r in rows))
    fields=['article_id','topic','topic_score','topic_method','topic_review_status']
    export_csv(ROOT/'data/enriched/topic_annotations.csv',fields,
               ([key,*[value[c] for c in fields[1:]]] for key,value in annotations.items()))
    counts=Counter((r['topic'],r['split'],r['priority']) for r in rows)
    export_csv(ROOT/'data/enriched/topic_summary.csv',['topic','split','priority','articles'],
               ([*key,n] for key,n in sorted(counts.items())))
    print('Annotated',len(rows),'articles:',dict(Counter(r['topic'] for r in rows)))


if __name__=='__main__':main()
