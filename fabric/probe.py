import json,importlib.util,os
info={'spark_version':spark.version,'ssl_enabled':spark.conf.get('spark.ssl.enabled','false'),
      'parallelism':spark.sparkContext.defaultParallelism,
      'packages':{n:bool(importlib.util.find_spec(n)) for n in ['torch','transformers','mlflow','pandas']},
      'columns':spark.table('newscheck_silver_articles').columns}
notebookutils.fs.put('Files/newscheck/runtime_probe.json',json.dumps(info),True)
print(info)
