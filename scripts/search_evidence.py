"""Search real published fact-checks and recent related coverage."""
import argparse
import json
import re
import hashlib
import sqlite3
import time
from datetime import datetime, timezone
from contextlib import closing
from pathlib import Path
import requests
from enrich_local import evidence_index
from credentials import fact_check_key, gnews_key
from prepare import ROOT

CACHE=ROOT/'data/enriched/api_cache.sqlite'


def cached_request(provider,query,url,params,headers=None,ttl=86400):
    CACHE.parent.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(json.dumps([provider,query,params],sort_keys=True).encode()).hexdigest()
    with closing(sqlite3.connect(CACHE)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS responses(cache_key TEXT PRIMARY KEY,provider TEXT,created REAL,payload TEXT)')
        db.commit()
        row=db.execute('SELECT created,payload FROM responses WHERE cache_key=?',(key,)).fetchone()
        if row and time.time()-row[0]<ttl:
            return json.loads(row[1]),{'cache_hit':True,'retrieved_utc':datetime.fromtimestamp(row[0],timezone.utc).isoformat()}
    try:response=requests.get(url,params=params,headers=headers,timeout=20)
    except requests.RequestException:raise RuntimeError(f'{provider} connection failed; retry later') from None
    if not response.ok:raise RuntimeError(f'{provider} returned HTTP {response.status_code}; no verdict inferred')
    try:payload=response.json()
    except ValueError:raise RuntimeError(f'{provider} did not return valid JSON') from None
    now=time.time()
    with closing(sqlite3.connect(CACHE)) as db:
        db.execute('INSERT OR REPLACE INTO responses VALUES(?,?,?,?)',(key,provider,now,json.dumps(payload)))
        db.commit()
    return payload,{'cache_hit':False,'retrieved_utc':datetime.fromtimestamp(now,timezone.utc).isoformat()}


def search_claim(query, live=False):
    records, vectorizer, evidence = evidence_index()
    similarities = (vectorizer.transform([query]) @ evidence.T).toarray()[0]
    matches = sorted(enumerate(similarities), key=lambda pair: (-pair[1], pair[0]))[:3]
    output = {"query": query, "status": "Candidates require human verification",
              "archive_matches": [{**records[i], "similarity": float(score)}
                                  for i, score in matches if score >= .20]}
    if live:
        key = fact_check_key()
        if not key:
            raise ValueError("Run scripts/configure_api_key.ps1 or set FACT_CHECK_API_KEY to enable live searches.")
        payload,metadata=cached_request('Google Fact Check',query,
            'https://factchecktools.googleapis.com/v1alpha1/claims:search',
            {'query':query,'languageCode':'en','pageSize':10},{'X-Goog-Api-Key':key})
        output['published_api_claims']=payload.get('claims',[])
        output['live_metadata']=metadata
    return output


def related_news(query):
    query = query.strip()
    if not query:
        raise ValueError('Enter a topic or claim to search for.')
    provider = 'GDELT'
    try:
        payload, metadata = cached_request(
            provider, query, 'https://api.gdeltproject.org/api/v2/doc/doc',
            {'query': query+' sourcelang:english', 'mode': 'ArtList',
             'format': 'json', 'maxrecords': 10, 'timespan': '7d'}, ttl=900)
    except RuntimeError:
        key = gnews_key()
        if not key:
            raise
        provider = 'GNews'
        search = ' '.join(re.findall(r'[^\W_]+', query))
        if len(search) > 200:
            search = search[:200].rpartition(' ')[0] or search[:200]
        if not search:
            raise ValueError('Enter at least one word to search for related coverage.')
        payload, metadata = cached_request(
            provider, search, 'https://gnews.io/api/v4/search',
            {'q': search, 'lang': 'en', 'max': 10, 'sortby': 'relevance'},
            {'X-Api-Key': key}, ttl=900)
    return {'query': query, 'purpose': 'Recent coverage for human comparison',
            'provider': provider, 'articles': payload.get('articles', []), 'metadata': metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--news", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = related_news(args.query) if args.news else search_claim(args.query, args.live)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
