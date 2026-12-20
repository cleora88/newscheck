"""Separate Spark ML clickbait classifier on the public headline benchmark."""
import json,time
from pyspark.sql import functions as F,Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer,NGram,SQLTransformer,CountVectorizer,IDF
from pyspark.ml.classification import LogisticRegression
tick=time.monotonic()
headlines=spark.read.json('Files/newscheck/clickbait_raw.jsonl.gz').dropDuplicates(['headline','label'])
conflicts=headlines.groupBy('headline').agg(F.countDistinct('label').alias('labels')).where('labels>1').select('headline')
headlines=headlines.join(conflicts,'headline','left_anti')
isot=spark.table('newscheck_categorized_articles').select(F.trim(F.regexp_replace(F.lower('title'),r'(?U)[^\w]+',' ')).alias('headline')).distinct()
headlines=headlines.join(isot,'headline','left_anti').withColumn('label',F.col('label').cast('double'))
minimum=min(r['count'] for r in headlines.groupBy('label').count().collect());train_n=int(minimum*.7);val_n=int(minimum*.15)
headlines=(headlines.withColumn('rank',F.row_number().over(Window.partitionBy('label').orderBy(F.xxhash64('headline'))))
    .where(F.col('rank')<=minimum).withColumn('split',F.when(F.col('rank')<=train_n,'train')
    .when(F.col('rank')<=train_n+val_n,'validation').otherwise('test')))
features=Pipeline(stages=[RegexTokenizer(inputCol='headline',outputCol='words',pattern=r'(?U)\W+',minTokenLength=2),
    NGram(n=2,inputCol='words',outputCol='bigrams'),SQLTransformer(statement='SELECT *, concat(words,bigrams) AS terms FROM __THIS__'),
    CountVectorizer(inputCol='terms',outputCol='counts',vocabSize=20000,minDF=2),IDF(inputCol='counts',outputCol='features')]).fit(headlines.where("split='train'"))
fitted=LogisticRegression(maxIter=80,regParam=.01).fit(features.transform(headlines.where("split='train'")))
def assess(split):
    rows=fitted.transform(features.transform(headlines.where(F.col('split')==split))).groupBy('label','prediction').count().collect()
    d={(int(r.label),int(r.prediction)):r['count'] for r in rows};tn,fp,fn,tp=[d.get(k,0) for k in [(0,0),(0,1),(1,0),(1,1)]]
    return {'macro_f1':(2*tn/max(1,2*tn+fp+fn)+2*tp/max(1,2*tp+fp+fn))/2,'confusion_matrix':[[tn,fp],[fn,tp]],
            'false_positive_rate':fp/max(1,tn+fp),'evaluation_rows':tn+fp+fn+tp}
report={'engine':'Spark ML / Fabric','model':'Separate clickbait logistic regression','train_counts':{'0':train_n,'1':train_n},
        'validation':assess('validation'),'held_out_test':assess('test'),'training_seconds':time.monotonic()-tick,
        'limitation':'Publisher-selected headline benchmark; transfer to ISOT is not validated'}
export={'vocabulary':features.stages[-2].vocabulary,'idf':features.stages[-1].idf.toArray().tolist(),
    'coefficients':fitted.coefficients.toArray().tolist(),'intercept':fitted.intercept,'winner':'logistic_regression','engine':'Spark ML / Fabric'}
fitted.write().overwrite().save('Files/newscheck/models/spark_clickbait')
features.write().overwrite().save('Files/newscheck/models/spark_clickbait_features')
articles=spark.table('newscheck_categorized_articles').select('article_id',
    F.trim(F.regexp_replace(F.lower('title'),r'(?U)[^\w]+',' ')).alias('headline'))
scored=fitted.transform(features.transform(articles))
from pyspark.ml.functions import vector_to_array
scored.select('article_id',vector_to_array('probability')[1].alias('clickbait_score')).write.format('delta').mode('overwrite').saveAsTable('newscheck_spark_clickbait_predictions')
notebookutils.fs.put('Files/newscheck/spark_clickbait_results.json',json.dumps(report,indent=2),True)
notebookutils.fs.put('Files/newscheck/spark_clickbait_inference.json',json.dumps(export),True)
import mlflow
mlflow.set_experiment('NewsCheck-Clickbait-Training')
with mlflow.start_run(run_name='Spark headline classifier'):
    mlflow.log_params({'training_rows':2*train_n,'engine':'Spark ML','task':'clickbait'})
    mlflow.log_metrics({'validation_macro_f1':report['validation']['macro_f1'],'test_macro_f1':report['held_out_test']['macro_f1']})
print(report)
