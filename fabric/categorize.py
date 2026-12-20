"""Content-only categories for the existing, group-separated benchmark partitions."""
from pyspark.sql import functions as F
from pyspark.sql.types import StructType,StructField,StringType,IntegerType

base=spark.table('newscheck_silver_articles').select('article_id','title','text','split','dataset_label').unionByName(
    spark.table('newscheck_gold_replay_queue').select('article_id','title','text','split','dataset_label'))
base=(base.withColumn('label',F.col('dataset_label').cast('double'))
    .withColumn('model_text',F.concat_ws('\n',F.regexp_replace('title',r'(?i)\bReuters\b',''),
        F.regexp_replace(F.regexp_replace('text',r'(?i)^.{0,110}?\(\s*Reuters\s*\)\s*[-–—]?\s*',''),r'(?i)\bReuters\b',''))))
schema=StructType([StructField('topic',StringType()),StructField('topic_score',IntegerType()),
    StructField('topic_method',StringType()),StructField('topic_review_status',StringType())])
annotate=F.udf(lambda title,text:topic_annotation(title,text),schema)
base.withColumn('_topic',annotate('title','text')).select('*','_topic.*').drop('_topic').write.format('delta').mode('overwrite').option('overwriteSchema','true').saveAsTable('newscheck_categorized_articles')
