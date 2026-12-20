# NewsCheck upgrade architecture

Public ISOT CSV + AVeriTeC JSON → repeatable Fabric pipeline → OneLake raw files → Spark bronze/silver/gold Delta tables → Power BI. A separate, held-out historical replay feeds Eventstream → Eventhouse → KQL. Operational review decisions remain in SQLite/Fabric SQL.

Final traditional classifiers train with Spark ML in Fabric. A separate pretrained BERT candidate trains through a Spark-executed PyTorch job; its actual training scope and execution mode must be recorded. Local scikit-learn results remain baseline history. Never relabel local results as Spark results.

Categories are transparent content-derived annotations in curated data, not replacements for original articles or truth labels. They are excluded from credibility model features. Original subject metadata leaks source/label and remains excluded.

Streamlit presents analysis, dataset exploration, actual model results, batch quality, evidence and architecture. Power BI remains a required independent deliverable. Shared services handle cached inference and optional, explicitly requested Google fact-check/GDELT retrieval. External results are candidates for human verification.

Keep models/data/results after verification. Stop local services and task Spark sessions; remove temporary streaming resources unless the user explicitly requests a running demonstration.
