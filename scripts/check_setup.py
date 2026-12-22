"""Report clone prerequisites without reading or printing credential values."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    'data/raw/True.csv': 'Download ISOT and extract True.csv.',
    'data/raw/Fake.csv': 'Download ISOT and extract Fake.csv.',
    'data/fact-checks/averitec-dev.json': 'Download the AVeriTeC development JSON.',
    'data/clickbait/clickbait_data.gz': 'Download the positive Stop Clickbait corpus.',
    'data/clickbait/non_clickbait_data.gz': 'Download the negative Stop Clickbait corpus.',
}
GENERATED = {
    'data/prepared/winner.joblib': 'Run scripts/train_local.py.',
    'data/prepared/model_split_manifest.csv': 'Run scripts/train_local.py.',
    'data/enriched/clickbait.joblib': 'Run scripts/enrich_local.py.',
    'data/enriched/enrichment_audit.json': 'Run scripts/enrich_local.py.',
    'data/enriched/review_queue.csv': 'Run scripts/enrich_local.py, then scripts/build_categories.py.',
    'data/enriched/evidence_candidates.csv': 'Run scripts/enrich_local.py.',
    'data/enriched/topic_annotations.csv': 'Run scripts/build_categories.py.',
    'data/enriched/editorial.sqlite': 'Run scripts/review_queue.py --limit 1.',
}

def main():
    missing = False
    for path, instruction in {**DATASETS, **GENERATED}.items():
        if not (ROOT/path).is_file():
            print(f'Missing: {path}. {instruction}')
            missing = True
    for label, var, filename in [
        ('Google Fact Check', 'FACT_CHECK_API_KEY', 'fact-check-key.xml'),
        ('GNews', 'GNEWS_API_KEY', 'gnews-key.xml'),
    ]:
        configured = bool(os.environ.get(var)) or (
            os.name == 'nt' and (Path.home()/'.newscheck'/filename).is_file()
        )
        print(f'Optional {label}: '+('credential present, validity unchecked' if configured else 'not configured'))
    for name in ('spark_inference.json', 'spark_clickbait_inference.json', 'bert_training_results.json', 'bert-trained.zip'):
        if not (ROOT/'data/cloud'/name).is_file():
            print(f'Optional Fabric artifact missing: data/cloud/{name}')
    print('See README.md for setup.' if missing else 'Local files are present. Launch Streamlit as shown in README.md.')
    return int(missing)

if __name__ == '__main__':
    raise SystemExit(main())
