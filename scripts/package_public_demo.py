"""Build the public Streamlit package from an explicit allowlist."""
import json
from zipfile import ZIP_DEFLATED, ZipFile

from run_local import ROOT, load_articles

MODULES = (
    'public_demo', 'inference', 'prepare', 'train_local', 'enrich_local',
    'run_local', 'topics', 'search_evidence', 'credentials',
)
ASSETS = (
    'data/cloud/spark_inference.json',
    'data/cloud/spark_clickbait_inference.json',
    'data/fact-checks/averitec-dev.json',
)

def main():
    article = next(
        row for row in load_articles(ROOT/'data/prepared')
        if row['id']=='isot-10' and row['split']=='test'
    )
    target = ROOT/'data/runtime/public-demo.zip'
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, 'w', ZIP_DEFLATED) as package:
        for name in [*(f'scripts/{module}.py' for module in MODULES), *ASSETS]:
            package.write(ROOT/name, name)
        package.writestr('requirements.txt',
            'streamlit>=1.55,<2\nscikit-learn>=1.6,<2\nrequests>=2.32,<3\n')
        package.writestr('scripts/demo_article.json',
            json.dumps({key:article[key] for key in ('title','text')}))
    print(f'{target} ({target.stat().st_size:,} bytes)')

if __name__=='__main__':
    main()
