"""Fabric Spark batch job. Attach NewsCheckLakehouse before executing curate(spark)."""
from pyspark.sql import functions as F


def curate(spark, input_path="Files/newscheck"):
    def csv(name):
        return (spark.read.option("header", True).option("multiLine", True)
                .option("escape", '"').csv(f"{input_path}/{name}.csv"))

    def save(name, frame):
        frame.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(name)

    raw = spark.read.json(f"{input_path}/bronze_articles.jsonl.gz")
    raw_reviews = spark.read.option("multiLine", True).json(f"{input_path}/averitec-dev.json")
    manifest = (csv("model_split_manifest")
                .select(F.col("file").alias("source_file"),
                        F.col("record").cast("long").alias("source_record"), "group_id", "split"))
    if raw.count() != 44898:
        raise ValueError("Unexpected ISOT source size")
    save("newscheck_bronze_articles", raw)
    save("newscheck_bronze_fact_checks", raw_reviews)

    cleaned = (raw
               .withColumn("title", F.trim(F.regexp_replace("title", r"\s+", " ")))
               .withColumn("body_clean", F.trim(F.regexp_replace("text", r"\s+", " ")))
               .withColumn("body_words", F.size(F.split("body_clean", " ")))
               .withColumn("blank_body", ~F.col("body_clean").rlike(r"[\p{L}\p{N}_]"))
               .withColumn("published_date", F.coalesce(*[
                   F.to_date(F.try_to_timestamp(F.trim("date"), F.lit(fmt)))
                   for fmt in ("MMMM d, yyyy", "MMM d, yyyy", "d-MMM-yy", "yyyy-MM-dd")]))
               .join(manifest, ["source_file", "source_record"], "left"))
    rejected = (cleaned.where(F.col("blank_body") | F.col("group_id").isNull())
                .withColumn("rejection_reason", F.when(F.col("blank_body"), "Blank article body")
                            .otherwise("Duplicate group or conflicting labels")))
    silver = (cleaned.where(~F.col("blank_body") & F.col("group_id").isNotNull())
              .withColumn("article_id", F.concat(F.lit("isot-"), F.col("group_id")))
              .withColumn("body_clean", F.regexp_replace("body_clean", r"(?i)\bReuters\b", "")))
    if silver.count() != 38198 or rejected.count() + silver.count() != raw.count():
        raise ValueError("Raw-to-silver row accounting failed")
    batch = silver.where(F.col("split") != "replay")
    if batch.count() != 38098:
        raise ValueError("Replay records leaked into the batch partition")
    save("newscheck_silver_articles", batch)
    save("newscheck_rejected_articles", rejected)
    reviews = (raw_reviews
               .select(F.col("claim").alias("claim_text"),
                       F.col("fact_checking_article").alias("review_url"),
                       F.col("label").alias("verdict"),
                       F.to_date(F.try_to_timestamp("claim_date", F.lit("dd-MM-yyyy"))).alias("claim_date"))
               .dropDuplicates(["claim_text", "review_url"]))
    save("newscheck_silver_fact_checks", reviews)

    scores = csv("review_queue").drop("title", "excerpt", "published_date", "split")
    for name, data_type in (("prediction", "int"), ("candidate_count", "int"),
                            ("decision_score", "double"), ("clickbait_score", "double")):
        scores = scores.withColumn(name, F.col(name).cast(data_type))
    queue = silver.join(scores, "article_id", "left")
    if queue.count() != 38198 or queue.where(F.col("priority").isNull()).take(1):
        raise ValueError("Enrichment join lost or duplicated records")
    save("newscheck_gold_review_queue", queue.where(F.col("split") != "replay"))
    save("newscheck_gold_replay_queue", queue.where(F.col("split") == "replay"))
    save("newscheck_gold_evidence_candidates", csv("evidence_candidates"))
    save("newscheck_batch_summary", batch.groupBy("split", "dataset_label", "published_date").count())
    metrics = [("Raw ISOT articles", raw.count()), ("Accepted unique articles", silver.count()),
               ("Rejected articles", rejected.count()), ("Batch articles", batch.count()),
               ("Reserved replay articles", 100), ("Published fact-check records", reviews.count()),
               ("Missing parsed dates", silver.where(F.col("published_date").isNull()).count())]
    save("newscheck_gold_quality", spark.createDataFrame(metrics, ["metric", "articles"]))
    test = (csv("test_predictions")
            .select(F.col("source_file"), F.col("csv_record_number").cast("long").alias("source_record"),
                    F.col("prediction").cast("int").alias("test_prediction")))
    evaluation = batch.where(F.col("split") == "test").join(test, ["source_file", "source_record"], "left")
    if evaluation.count() != 5715 or evaluation.where(F.col("test_prediction").isNull()).take(1):
        raise ValueError("Incomplete held-out evaluation")
    save("newscheck_test_predictions", evaluation)
    save("newscheck_fact_checks", csv("fact_checks"))
    print(dict(metrics))
    return dict(metrics)

