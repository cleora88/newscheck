"""Fine-tune official BERT-Mini on a Spark worker; no laptop training or fabricated scores."""
import json,gzip,tempfile,zipfile,time,uuid,os
from pathlib import Path
from pyspark.sql import functions as F,Window
started=time.monotonic()
data=spark.table('newscheck_categorized_articles')
train=data.where("split='train'")
minimum=min(r['count'] for r in train.groupBy('label').count().collect())
balanced=(train.withColumn('_rank',F.row_number().over(Window.partitionBy('label').orderBy(F.xxhash64('article_id'))))
          .where(F.col('_rank')<=minimum).drop('_rank'))
evaluation=data.where("split IN ('validation','test')")
records=balanced.unionByName(evaluation).select('article_id','model_text','label','split')
driver_dir=Path(tempfile.mkdtemp(prefix='newscheck-bert-'))
input_path=driver_dir/'bert_input.jsonl.gz'
with gzip.open(input_path,'wt',encoding='utf-8') as handle:
    for row in records.toLocalIterator():
        value=row.asDict();value['model_text']=value['model_text'][:8000]
        handle.write(json.dumps(value)+'\n')
notebookutils.fs.cp('Files/newscheck/bert-pretrained.zip','file:'+str(driver_dir/'bert-pretrained.zip'))
spark.sparkContext.addFile(str(input_path));spark.sparkContext.addFile(str(driver_dir/'bert-pretrained.zip'))

def train_worker():
    import os,json,gzip,tempfile,zipfile,time,random,io
    from pathlib import Path
    import numpy as np
    import torch
    from torch.utils.data import DataLoader,Dataset
    from transformers import BertForSequenceClassification,BertTokenizerFast
    from pyspark import SparkFiles,TaskContext
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    start=time.monotonic();folder=Path(tempfile.mkdtemp())
    with zipfile.ZipFile(SparkFiles.get('bert-pretrained.zip')) as archive:archive.extractall(folder/'pretrained')
    tokenizer=BertTokenizerFast(vocab_file=str(folder/'pretrained/vocab.txt'),do_lower_case=True)
    model=BertForSequenceClassification.from_pretrained(str(folder/'pretrained'),num_labels=2,local_files_only=True)
    with gzip.open(SparkFiles.get('bert_input.jsonl.gz'),'rt') as source:rows=[json.loads(line) for line in source]
    class Articles(Dataset):
        def __init__(self,split):
            self.rows=[r for r in rows if r['split']==split]
            self.tokens=tokenizer([r['model_text'] for r in self.rows],truncation=True,padding='max_length',max_length=128,return_tensors='pt')
        def __len__(self):return len(self.rows)
        def __getitem__(self,i):return {**{k:v[i] for k,v in self.tokens.items()},'labels':torch.tensor(int(self.rows[i]['label']))}
    train_ds,val_ds,test_ds=[Articles(split) for split in ['train','validation','test']]
    loader=DataLoader(train_ds,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(42))
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    def evaluate(dataset):
        model.eval();labels=[];predictions=[];margins=[]
        with torch.inference_mode():
            for batch in DataLoader(dataset,batch_size=64):
                y=batch.pop('labels');logits=model(**batch).logits
                labels.extend(y.tolist());predictions.extend(logits.argmax(1).tolist());margins.extend((logits[:,1]-logits[:,0]).tolist())
        cm=[[0,0],[0,0]]
        for label,pred in zip(labels,predictions):cm[label][pred]+=1
        tn,fp=cm[0];fn,tp=cm[1]
        metrics={'macro_f1':(2*tn/max(1,2*tn+fp+fn)+2*tp/max(1,2*tp+fp+fn))/2,
          'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'accuracy':(tn+tp)/max(1,len(labels)),
          'false_positive_rate':fp/max(1,tn+fp),'confusion_matrix':cm,'evaluation_rows':len(labels)}
        return metrics,predictions,margins
    best=-1;history=[]
    for epoch in range(2):
        model.train();loss_sum=0
        for step,batch in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True);loss=model(**batch).loss;loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();loss_sum+=float(loss.detach())
            if step%100==0:print(f'BERT epoch {epoch+1}/2: {step}/{len(loader)} batches; loss={loss_sum/step:.4f}',flush=True)
        metrics,_,_=evaluate(val_ds);history.append({'epoch':epoch+1,'loss':loss_sum/len(loader),**metrics})
        print('BERT validation',history[-1],flush=True)
        if metrics['macro_f1']>best:
            best=metrics['macro_f1'];model.save_pretrained(folder/'trained');tokenizer.save_pretrained(folder/'trained')
    model=BertForSequenceClassification.from_pretrained(str(folder/'trained'),local_files_only=True)
    validation,_,val_margins=evaluate(val_ds);test,predictions,margins=evaluate(test_ds)
    report={'checkpoint':'google/bert_uncased_L-4_H-256_A-4','revision':'387825ce42dbb39b87911cdf8e383ee3b25184f8',
       'variant':'BERT-Mini (4 layers, hidden size 256)','engine':'PyTorch in Fabric Spark RDD executor',
       'spark_task_partition':TaskContext.get().partitionId(),'execution_mode':'Single Spark worker, CPU; not multi-node DDP',
       'training_rows':len(train_ds),'balanced_training_counts':{'real':len(train_ds)//2,'fake':len(train_ds)//2},
       'epochs':2,'max_tokens':128,'max_input_characters':8000,'batch_size':32,'learning_rate':3e-5,
       'history':history,'validation':validation,'held_out_test':test,'training_seconds':time.monotonic()-start,
       'uncertainty_margin':float(np.quantile(np.abs(val_margins),.15)),
       'limitation':'First 128 tokens of historical English articles; source bias remains; no automatic fact verification.'}
    (folder/'trained/training_results.json').write_text(json.dumps(report,indent=2))
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_STORED) as archive:
        for path in (folder/'trained').iterdir():archive.write(path,path.name)
    return {'report':report,'artifact':buffer.getvalue(),'test_predictions':[
        {'article_id':r['article_id'],'label':int(r['label']),'prediction':p,'decision_score':m}
        for r,p,m in zip(test_ds.rows,predictions,margins)]}

result=spark.sparkContext.parallelize([0],1).map(lambda _:train_worker()).collect()[0]
artifact=driver_dir/'bert-trained.zip';artifact.write_bytes(result['artifact'])
notebookutils.fs.cp('file:'+str(artifact),'Files/newscheck/bert-trained.zip',True)
report=result['report'];report.update(spark_version=spark.version,total_seconds=time.monotonic()-started,run_id=uuid.uuid4().hex)
notebookutils.fs.put('Files/newscheck/bert_training_results.json',json.dumps(report,indent=2),True)
spark.createDataFrame(result['test_predictions']).write.format('delta').mode('overwrite').saveAsTable('newscheck_bert_test_predictions')
import mlflow
mlflow.set_experiment('NewsCheck-BERT-Training')
with mlflow.start_run(run_name='BERT-Mini full fine-tuning') as run:
    mlflow.log_params({k:report[k] for k in ['checkpoint','revision','engine','training_rows','epochs','max_tokens','batch_size','learning_rate']})
    mlflow.log_metrics({'validation_macro_f1':report['validation']['macro_f1'],'test_macro_f1':report['held_out_test']['macro_f1']})
    mlflow.log_artifact(str(artifact));report['mlflow_run_id']=run.info.run_id
notebookutils.fs.put('Files/newscheck/bert_training_results.json',json.dumps(report,indent=2),True)
print(json.dumps(report,indent=2))
