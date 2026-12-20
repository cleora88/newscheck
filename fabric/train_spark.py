"""Final traditional candidates: actual Spark ML fitting and evaluation in Fabric."""
import json,time,math,uuid
from datetime import datetime,timezone
from pyspark.sql import functions as F,Window
from pyspark.sql.types import StructType,StructField,StringType,IntegerType
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer,NGram,CountVectorizer,IDF,SQLTransformer
from pyspark.ml.classification import LogisticRegression,LinearSVC,NaiveBayes,RandomForestClassifier
from pyspark.ml.functions import vector_to_array

started=time.monotonic();run_id=uuid.uuid4().hex
raw=spark.table('newscheck_silver_articles')
replay=spark.table('newscheck_gold_replay_queue')
base=raw.select('article_id','title','text','split','dataset_label').unionByName(
    replay.select('article_id','title','text','split','dataset_label'))
base=(base.withColumn('label',F.col('dataset_label').cast('double'))
      .withColumn('model_text',F.concat_ws('\n',F.regexp_replace('title',r'(?i)\bReuters\b',''),
        F.regexp_replace(F.regexp_replace('text',r'(?i)^.{0,110}?\(\s*Reuters\s*\)\s*[-–—]?\s*',''),r'(?i)\bReuters\b',''))))
topic_schema=StructType([StructField('topic',StringType()),StructField('topic_score',IntegerType()),
    StructField('topic_method',StringType()),StructField('topic_review_status',StringType())])
annotate=F.udf(lambda title,text:topic_annotation(title,text),topic_schema)
base=base.withColumn('_topic',annotate('title','text')).select('*','_topic.*').drop('_topic').cache()
base.write.format('delta').mode('overwrite').option('overwriteSchema','true').saveAsTable('newscheck_categorized_articles')
train_all=base.where("split='train'")
minimum=min(r['count'] for r in train_all.groupBy('label').count().collect())
train=(train_all.withColumn('_rank',F.row_number().over(Window.partitionBy('label').orderBy(F.xxhash64('article_id'))))
       .where(F.col('_rank')<=minimum).drop('_rank'))
feature=Pipeline(stages=[RegexTokenizer(inputCol='model_text',outputCol='words',pattern=r'(?U)\W+',minTokenLength=2),
    NGram(n=2,inputCol='words',outputCol='bigrams'),
    SQLTransformer(statement='SELECT *, concat(words,bigrams) AS terms FROM __THIS__'),
    CountVectorizer(inputCol='terms',outputCol='counts',vocabSize=12000,minDF=3),
    IDF(inputCol='counts',outputCol='features')]).fit(train)
training=feature.transform(train).select('article_id','label','features').cache();training.count()
validation=feature.transform(base.where("split='validation'")).cache();validation.count()
test=feature.transform(base.where("split='test'")).cache();test.count()

def evaluate(pred):
    counts={(int(r.label),int(r.prediction)):r['count'] for r in pred.groupBy('label','prediction').count().collect()}
    tn,fp,fn,tp=[counts.get(k,0) for k in [(0,0),(0,1),(1,0),(1,1)]]
    f1real=2*tn/max(1,2*tn+fp+fn);f1fake=2*tp/max(1,2*tp+fp+fn)
    return {'macro_f1':(f1real+f1fake)/2,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),
        'accuracy':(tp+tn)/max(1,tp+tn+fp+fn),'false_positive_rate':fp/max(1,fp+tn),
        'confusion_matrix':[[tn,fp],[fn,tp]],'evaluation_rows':tn+fp+fn+tp}

candidates={'naive_bayes':NaiveBayes(smoothing=1),
    'logistic_regression':LogisticRegression(maxIter=80,regParam=.01),
    'linear_svm':LinearSVC(maxIter=80,regParam=.01),
    'random_forest':RandomForestClassifier(numTrees=30,maxDepth=8,maxMemoryInMB=128,seed=42)}
results={};models={}
import mlflow
mlflow.set_experiment('NewsCheck-Spark-Training')
for name,estimator in candidates.items():
    tick=time.monotonic()
    with mlflow.start_run(run_name=name) as tracking:
        fitted=estimator.fit(training);seconds=time.monotonic()-tick
        prediction=fitted.transform(validation).cache();metrics=evaluate(prediction)
        mlflow.log_params({'engine':'Spark ML','training_rows':minimum*2,'features':12000,'data_split':'original_group_manifest','balanced':True})
        mlflow.log_metrics({k:v for k,v in metrics.items() if isinstance(v,(int,float))})
        mlflow.log_metric('training_seconds',seconds)
        fitted.write().overwrite().save('Files/newscheck/models/spark_'+name)
        results[name]={**metrics,'training_seconds':seconds,'engine':'Spark ML / Fabric',
                       'split':'validation','mlflow_run_id':tracking.info.run_id}
        models[name]=fitted;print(name,results[name],flush=True);prediction.unpersist()
winner=max(results,key=lambda n:(results[n]['macro_f1'],-results[n]['false_positive_rate']))
winner_model=models[winner];test_metrics=evaluate(winner_model.transform(test))
test_predictions=winner_model.transform(test).select('article_id','label','prediction','topic')
test_predictions.write.format('delta').mode('overwrite').saveAsTable('newscheck_spark_test_predictions')
score=vector_to_array('rawPrediction')
margin=(score[1]-score[0]) if winner=='naive_bayes' else score[1]
threshold=winner_model.transform(validation).select(F.abs(margin).alias('distance')).approxQuantile('distance',[.15],.001)[0]
all_predictions=winner_model.transform(feature.transform(base)).withColumn('decision_score',margin)
all_predictions.select('article_id','split','label','prediction','decision_score','topic').write.format('delta').mode('overwrite').saveAsTable('newscheck_spark_predictions')
export={'vocabulary':feature.stages[-2].vocabulary,'idf':feature.stages[-1].idf.toArray().tolist(),
        'winner':winner,'uncertainty_margin':threshold,'engine':'Spark ML / Fabric','run_id':run_id}
if winner in ('linear_svm','logistic_regression'):
    export.update(coefficients=winner_model.coefficients.toArray().tolist(),intercept=winner_model.intercept)
elif winner=='naive_bayes':export.update(theta=winner_model.theta.toArray().tolist(),pi=winner_model.pi.toArray().tolist())
else:export['inference_note']='Use the saved Spark model for random-forest inference'
report={'run_id':run_id,'trained_utc':datetime.now(timezone.utc).isoformat(),'execution_engine':'Spark ML / Fabric',
    'spark_version':spark.version,'balanced_training_counts':{'real':minimum,'fake':minimum},
    'validation':results,'winner':winner,'held_out_test':test_metrics,'uncertainty_margin':threshold,
    'total_seconds':time.monotonic()-started,'limitations':'Historical source-biased benchmark; topics are unreviewed rule annotations, excluded from features.'}
summary=base.groupBy('topic','split','label').count().collect()
notebookutils.fs.put('Files/newscheck/spark_training_results.json',json.dumps(report,indent=2),True)
notebookutils.fs.put('Files/newscheck/spark_inference.json',json.dumps(export),True)
notebookutils.fs.put('Files/newscheck/spark_topic_summary.json',json.dumps([r.asDict() for r in summary]),True)
notebookutils.fs.put('Files/newscheck/spark_test_predictions.json',json.dumps([r.asDict() for r in test_predictions.collect()]),True)
print(json.dumps(report,indent=2));base.unpersist();training.unpersist();validation.unpersist();test.unpersist()
