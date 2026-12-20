"""Cached inference for trusted, persisted models; training never occurs during analysis."""
import json,re,time,threading,zipfile
from functools import lru_cache
import joblib
import numpy as np
from prepare import ROOT,normalize
from train_local import model_text
from enrich_local import route
from topics import topic_annotation
from search_evidence import search_claim


class Analyzer:
    def __init__(self, *, public_demo=False):
        self.public_demo = public_demo
        self.baseline=None if public_demo else joblib.load(ROOT/'data/prepared/winner.joblib')
        self.clickbait=None if public_demo else joblib.load(ROOT/'data/enriched/clickbait.joblib')
        self.audit={} if public_demo else json.loads((ROOT/'data/enriched/enrichment_audit.json').read_text())
        path=ROOT/'data/cloud/spark_inference.json'
        self.spark=json.loads(path.read_text()) if path.exists() else None
        self.vocab={term:i for i,term in enumerate(self.spark['vocabulary'])} if self.spark else {}
        clickpath=ROOT/'data/cloud/spark_clickbait_inference.json'
        self.spark_click=json.loads(clickpath.read_text()) if clickpath.exists() else None
        self.click_vocab={term:i for i,term in enumerate(self.spark_click['vocabulary'])} if self.spark_click else {}
        if public_demo and not (self.spark and self.spark_click):
            raise RuntimeError('Both Spark exports are required for the public demo')
        self.lock=threading.Lock();self.bert=None

    def available(self):
        if self.public_demo:
            return ['Spark winner']
        options=['Spark winner','Local baseline'] if self.spark else ['Local baseline']
        if (ROOT/'data/cloud/bert_training_results.json').exists() and (ROOT/'data/cloud/bert-trained.zip').exists():options.append('BERT-Mini')
        return options

    def spark_score(self,text):
        return self.exported_score(text,self.spark,self.vocab)

    @staticmethod
    def exported_score(text,export,vocabulary):
        tokens=[t for t in re.split(r'\W+',text.lower()) if len(t)>=2]
        terms=tokens+[' '.join(pair) for pair in zip(tokens,tokens[1:])]
        features=np.zeros(len(vocabulary))
        for term in terms:
            if term in vocabulary:features[vocabulary[term]]+=1
        features*=np.asarray(export['idf'])
        if 'coefficients' in export:return float(np.dot(features,export['coefficients'])+export['intercept'])
        if 'theta' in export:
            scores=np.asarray(export['theta'])@features+np.asarray(export['pi'])
            return float(scores[1]-scores[0])
        raise ValueError('The Spark winner requires its cloud inference pipeline; use another available model')

    def bert_score(self,text):
        import torch
        from transformers import BertForSequenceClassification,BertTokenizerFast
        if self.bert is None:
            folder=ROOT/'data/models/bert-trained';folder.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(ROOT/'data/cloud/bert-trained.zip') as archive:
                for member in archive.namelist():
                    if not (folder/member).resolve().is_relative_to(folder.resolve()):raise ValueError('Unsafe model archive')
                archive.extractall(folder)
            tokenizer=BertTokenizerFast.from_pretrained(folder,local_files_only=True)
            model=BertForSequenceClassification.from_pretrained(folder,local_files_only=True).eval()
            torch.set_num_threads(4);self.bert=(tokenizer,model)
        tokenizer,model=self.bert
        with torch.inference_mode():
            logits=model(**tokenizer(text[:8000],truncation=True,max_length=128,return_tensors='pt')).logits[0]
        return float(logits[1]-logits[0])

    @lru_cache(maxsize=64)
    def _predict(self,title,body,model):
        tick=time.perf_counter();text=model_text({'title':title,'text':body},True)
        with self.lock:
            if model=='Spark winner':
                if not self.spark:raise ValueError('Spark training artifact is not available')
                margin=self.spark_score(text);threshold=self.spark['uncertainty_margin'];name=self.spark['winner'];engine=self.spark['engine']
            elif model=='BERT-Mini':
                path=ROOT/'data/cloud/bert_training_results.json'
                if not path.exists():raise ValueError('BERT training has not completed')
                report=json.loads(path.read_text());margin=self.bert_score(text)
                threshold=report['uncertainty_margin'];name='BERT-Mini';engine=report['engine']
            else:
                margin=float(self.baseline.decision_function([text])[0]);threshold=self.audit.get('local_baseline_uncertainty_margin',self.audit['uncertainty_margin'])
                name='linear_svm';engine='Local scikit-learn baseline'
            if self.spark_click:
                headline=re.sub(r'[^\w]+',' ',title.lower()).strip()
                score=self.exported_score(headline,self.spark_click,self.click_vocab)
                click=float(1/(1+np.exp(-np.clip(score,-700,700))))
            else:click=float(self.clickbait.predict_proba([normalize(title)])[0,1])
        priority,reason,color=route(margin,click,threshold)
        return {'priority':priority,'reason':reason,'color':color,'decision_score':margin,
            'credibility_flag':margin>0,'clickbait_score':click,'clickbait_engine':'Spark ML / Fabric' if self.spark_click else 'Local baseline','model':name,'training_engine':engine,
            **topic_annotation(title,body),'candidates':search_claim(title)['archive_matches'],
            'first_inference_ms':(time.perf_counter()-tick)*1000}

    def predict(self,title,body,model=None):
        if not title.strip() or not body.strip():raise ValueError('Enter a headline and article body')
        if len(title)>2000 or len(body)>100000:raise ValueError('Use a headline up to 2,000 characters and body up to 100,000 characters')
        model=model or ('Spark winner' if self.spark else 'Local baseline')
        if model not in self.available():raise ValueError('Model is unknown or its completed artifact is unavailable')
        tick=time.perf_counter();before=self._predict.cache_info().hits
        result=dict(self._predict.__wrapped__(self,title,body,model) if self.public_demo else self._predict(title,body,model))
        result.update(response_ms=(time.perf_counter()-tick)*1000,cache_hit=self._predict.cache_info().hits>before)
        return result
