"""Local NewsCheck interface. Run with python scripts/app.py; Ctrl+C stops it."""
import argparse
import csv
import json
import math
import sqlite3
import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import joblib
from prepare import ROOT, normalize
from enrich_local import route
from train_local import model_text
from search_evidence import search_claim
from review_queue import DB, sync
from inference import Analyzer


class Application:
    def __init__(self):
        with (ROOT/'data/enriched/review_queue.csv').open(encoding='utf-8',newline='') as handle:
            self.rows=list(csv.DictReader(handle))
        self.by_id={r['article_id']:r for r in self.rows}
        self.candidates=defaultdict(list)
        with (ROOT/'data/enriched/evidence_candidates.csv').open(encoding='utf-8',newline='') as handle:
            for row in csv.DictReader(handle): self.candidates[row['article_id']].append(row)
        self.audit=json.loads((ROOT/'data/enriched/enrichment_audit.json').read_text())
        self.analyzer=Analyzer()
        self.lock=threading.Lock()
        sync()

    def statuses(self):
        with sqlite3.connect(DB) as db:
            return dict(db.execute('SELECT article_id,decision FROM decisions'))


class Handler(BaseHTTPRequestHandler):
    server_version='NewsCheck'

    def reply(self, value, code=200):
        payload=json.dumps(value,ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers();self.wfile.write(payload)

    def valid_host(self):
        return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')

    def do_GET(self):
        if not self.valid_host(): return self.reply({'error':'Local access only'},403)
        app=self.server.application
        path=urlsplit(self.path)
        args={k:v[0] for k,v in parse_qs(path.query).items()}
        if path.path=='/':
            body=(ROOT/'ui/index.html').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers();self.wfile.write(body);return
        if path.path=='/api/health':
            return self.reply({'status':'ready','articles':len(app.rows),'cloud_jobs_started':False})
        if path.path=='/api/summary':
            return self.reply({'articles':len(app.rows),'priorities':dict(Counter(r['priority'] for r in app.rows)),
                               'replay_articles':sum(r['split']=='replay' for r in app.rows),
                               'candidate_articles':sum(int(r['candidate_count'])>0 for r in app.rows),
                               'clickbait_test_f1':app.audit['test_macro_f1']})
        if path.path=='/api/articles':
            try:
                offset=max(0,int(args.get('offset','0')))
                threshold=float(args.get('clickbait','0'))
                if not math.isfinite(threshold) or not 0<=threshold<=1: raise ValueError()
            except ValueError: return self.reply({'error':'Invalid filter'},400)
            rows=[r for r in app.rows if args.get('q','').casefold() in r['title'].casefold()
                  and (not args.get('priority') or r['priority']==args['priority'])
                  and (not args.get('split') or r['split']==args['split'])
                  and (not args.get('topic') or r.get('topic')==args['topic'])
                  and (args.get('evidence')!='found' or int(r['candidate_count'])>0)
                  and (args.get('evidence')!='missing' or int(r['candidate_count'])==0)
                  and float(r['clickbait_score'])>=threshold]
            statuses=app.statuses()
            fields=('article_id','title','priority','priority_color','split','published_date','clickbait_status','candidate_count','topic')
            return self.reply({'total':len(rows),'offset':offset,'rows':[
                {**{k:r.get(k,'') for k in fields},'review_status':statuses.get(r['article_id'],'Pending')}
                for r in rows[offset:offset+30]]})
        if path.path=='/api/article':
            row=app.by_id.get(args.get('id'))
            if not row: return self.reply({'error':'Article not found'},404)
            return self.reply({'article':{**row,'review_status':app.statuses().get(row['article_id'],'Pending')},
                               'candidates':app.candidates[row['article_id']]})
        return self.reply({'error':'Not found'},404)

    def do_POST(self):
        if not self.valid_host(): return self.reply({'error':'Local access only'},403)
        origin=self.headers.get('Origin')
        allowed=(f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}')
        if origin and origin not in allowed: return self.reply({'error':'Cross-site requests denied'},403)
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':
            return self.reply({'error':'Expected JSON'},415)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=150000: return self.reply({'error':'Request too large or empty'},413)
            data=json.loads(self.rfile.read(length))
            if not isinstance(data,dict): raise ValueError()
        except (ValueError,UnicodeError): return self.reply({'error':'Invalid JSON'},400)
        app=self.server.application
        if self.path=='/api/predict':
            title=data.get('title','');body=data.get('text','')
            if not isinstance(title,str) or not isinstance(body,str) or not title.strip() or not body.strip():
                return self.reply({'error':'Enter a headline and article body'},400)
            try:return self.reply(app.analyzer.predict(title,body,data.get('model')))
            except ValueError as error:return self.reply({'error':str(error)},400)
        if self.path=='/api/decision':
            article=data.get('article_id');decision=data.get('decision')
            if not isinstance(article,str) or article not in app.by_id or decision not in ('escalated','dismissed','evidence_checked'):
                return self.reply({'error':'Invalid article or decision'},400)
            with sqlite3.connect(DB) as db:
                db.execute('PRAGMA foreign_keys=ON')
                db.execute('''INSERT INTO decisions VALUES(?,?,?) ON CONFLICT(article_id) DO UPDATE SET
                           decision=excluded.decision,reviewed_utc=excluded.reviewed_utc''',
                           (article,decision,datetime.now(timezone.utc).isoformat()))
            return self.reply({'status':'saved','decision':decision})
        return self.reply({'error':'Not found'},404)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    server.application=Application()
    print(f'NewsCheck ready: http://127.0.0.1:{args.port} | {len(server.application.rows):,} articles',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__=='__main__': main()
