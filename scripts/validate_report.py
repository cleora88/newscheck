"""Validate PBIR schemas with one shared, cached reference resolver."""
import json
from functools import cache
from pathlib import Path
import requests
import jsonschema
from referencing import Registry, Resource


@cache
def retrieve(uri):
    response=requests.get(uri,timeout=30)
    response.raise_for_status()
    print(f'Schema downloaded: {len(response.content):,} bytes (100%)',flush=True)
    return Resource.from_contents(response.json())


def main():
    root=Path(__file__).resolve().parents[1]/'powerbi/NewsCheckEnhanced.Report'
    registry=Registry(retrieve=retrieve)
    count=0
    for path in root.rglob('*.json'):
        data=json.loads(path.read_text(encoding='utf-8'))
        if '$schema' not in data: continue
        schema=retrieve(data['$schema']).contents
        validator=jsonschema.validators.validator_for(schema)(schema,registry=registry)
        validator.validate(data);count+=1
        print('Schema checked:',path.name,count,flush=True)
    print(f'Validated {count} report definitions.')


if __name__=='__main__': main()
