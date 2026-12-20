"""Idempotent Spark business enrichment and Delta MERGE; never retrain during scoring."""
import json,time,uuid,re
from pyspark.sql import functions as F
from delta.tables import DeltaTable
from pyspark.ml.feature import RegexTokenizer
started=time.monotonic();run_id=uuid.uuid4().hex
articles=spark.table('newscheck_categorized_articles')
scores=(spark.read.option('header',True).option('multiLine',True).option('escape','"').csv('Files/newscheck/review_queue.csv')
        .select('article_id',F.col('candidate_count').cast('int').alias('candidate_count'),'evidence_status'))
training=json.loads(notebookutils.fs.head('Files/newscheck/spark_training_results.json',1024*1024))
threshold=training['uncertainty_margin']
def read_export(name):
    return json.loads(spark.read.text('Files/newscheck/'+name,wholetext=True).first().value)
credibility=read_export('spark_inference.json')
clickbait=read_export('spark_clickbait_inference.json')
click_report=json.loads(notebookutils.fs.head('Files/newscheck/spark_clickbait_results.json',1024*1024))
version=training['run_id']+'-click-'+str(click_report['training_seconds'])

def make_scorer(export):
    weights={term:export['idf'][i]*export['coefficients'][i] for i,term in enumerate(export['vocabulary'])}
    intercept=export['intercept']
    def score(tokens):
        terms=tokens+[' '.join(pair) for pair in zip(tokens,tokens[1:])]
        return float(intercept+sum(weights.get(term,0) for term in terms))
    return F.udf(score,'double')

cred_score=make_scorer(credibility);click_score=make_scorer(clickbait)
source=(articles.join(scores,'article_id','left').withColumn('model_version',F.lit(version))
    .withColumn('content_hash',F.sha2(F.concat_ws('|','title','text','topic','model_version',F.col('candidate_count').cast('string')),256)))

def score_changed(frame):
    headline=F.trim(F.regexp_replace(F.lower('title'),r'(?U)[^\w]+',' '))
    frame=frame.withColumn('_headline',headline)
    for source_column,target_column in [('model_text','_cred_tokens'),('_headline','_click_tokens')]:
        frame=RegexTokenizer(inputCol=source_column,outputCol=target_column,pattern=r'(?U)\W+',minTokenLength=2).transform(frame)
    return (frame.withColumn('decision_score',cred_score('_cred_tokens'))
        .withColumn('prediction',(F.col('decision_score')>0).cast('double'))
        .withColumn('clickbait_score',1/(1+F.exp(-click_score('_click_tokens'))))
        .withColumn('priority',F.when(F.abs('decision_score')<=threshold,'Manual review').when(F.col('prediction')==1,'High priority')
                    .when(F.col('clickbait_score')>=.5,'Headline review').otherwise('Standard queue'))
        .drop('_headline','_cred_tokens','_click_tokens'))
target='newscheck_gold_articles_v2'

def merge_once():
    incoming=source.cache();total=incoming.count()
    if spark.catalog.tableExists(target):
        old=spark.table(target).select('article_id',F.col('content_hash').alias('old_hash'))
        changed=incoming.join(old,'article_id','left').where(F.col('old_hash').isNull()|(F.col('content_hash')!=F.col('old_hash'))).drop('old_hash').cache()
        count=changed.count()
        if count:
            (DeltaTable.forName(spark,target).alias('t').merge(score_changed(changed).alias('s'),'t.article_id=s.article_id')
             .whenMatchedUpdateAll().whenNotMatchedInsertAll().execute())
        changed.unpersist()
    else:
        count=total;score_changed(incoming).write.format('delta').mode('overwrite').saveAsTable(target)
    incoming.unpersist();return count,total

first,total=merge_once();second,_=merge_once()
assert second==0,'Unchanged rerun must not rewrite article rows'
gold=spark.table(target)
reference=spark.table('newscheck_spark_predictions').select('article_id',F.col('decision_score').alias('reference_score'))
assert gold.join(reference,'article_id').where(F.abs(F.col('decision_score')-F.col('reference_score'))>1e-7).count()==0,'Exported credibility inference differs from fitted Spark model'
click_reference=spark.table('newscheck_spark_clickbait_predictions').select('article_id',F.col('clickbait_score').alias('reference_clickbait'))
assert gold.join(click_reference,'article_id').where(F.abs(F.col('clickbait_score')-F.col('reference_clickbait'))>1e-7).count()==0,'Exported clickbait inference differs from fitted Spark model'
gold.groupBy('topic','split','priority').count().write.format('delta').mode('overwrite').saveAsTable('newscheck_gold_topic_summary')
metrics={'run_id':run_id,'source_rows':total,'first_run_changed_rows':first,'unchanged_rerun_changed_rows':second,
    'duration_seconds':time.monotonic()-started,'model_version':version,'scored_rows':first+second,
    'credibility_and_clickbait_parity_rows':gold.count(),
    'training_trigger':'Separate on-demand notebook; not invoked by incremental scoring'}
notebookutils.fs.put('Files/newscheck/batch_optimization.json',json.dumps(metrics,indent=2),True)
notebookutils.fs.put('Files/newscheck/spark_all_predictions.json',json.dumps([r.asDict() for r in
    gold.select('article_id','prediction','decision_score','clickbait_score','priority','topic','model_version').collect()]),True)
notebookutils.fs.put('Files/newscheck/gold_topic_summary.json',json.dumps([r.asDict() for r in
    gold.groupBy('topic','split','priority').count().collect()]),True)
print(metrics)
