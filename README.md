# NewsCheck

NewsCheck is a CDDA project for prioritizing English news articles for human review. It scores article text, labels topics, estimates clickbait likelihood, and retrieves candidate published evidence. The repository contains a local reproduction path and Fabric notebook sources.

## Project presentation

- [Final report (PDF)](docs/NewsCheck_Report.pdf)
- [Defense slides (PowerPoint)](docs/NewsCheck_Defense.pptx)

## Start from a clean clone

Install Python 3.12 or newer, then clone the project. These commands are for Windows PowerShell.

```powershell
git clone https://github.com/cleora88/newscheck.git
cd newscheck
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the source files below and preserve their filenames. Create the indicated folders under the repository root.

| Source | Local path |
| --- | --- |
| [ISOT CSV distribution](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) | `data/raw/True.csv` and `data/raw/Fake.csv` |
| [AVeriTeC](https://fever.ai/dataset/averitec.html), development split | `data/fact-checks/averitec-dev.json` |
| [Stop Clickbait corpus](https://github.com/bhargaviparanjape/clickbait), compressed positive and negative headline files | `data/clickbait/clickbait_data.gz` and `data/clickbait/non_clickbait_data.gz` |

Download source files under their respective terms. If an AI assistant downloads any files for you, ask it to show actual byte or percentage progress.

```powershell
.\.venv\Scripts\python.exe scripts/check_setup.py
.\.venv\Scripts\python.exe scripts/train_local.py
.\.venv\Scripts\python.exe scripts/enrich_local.py
.\.venv\Scripts\python.exe scripts/build_categories.py
.\.venv\Scripts\python.exe scripts/review_queue.py --limit 1
.\.venv\Scripts\python.exe scripts/check_setup.py
.\.venv\Scripts\python.exe -m streamlit run scripts/streamlit_app.py --server.address 127.0.0.1
```

Open the URL printed by Streamlit (usually http://127.0.0.1:8501). Select **Local baseline**, click **Load held-out demo article**, then **Analyze article**. This setup trains the reproducible local baseline, prepares the article and evidence queue, and initializes SQLite. Stop the server with Ctrl+C. The original Fabric-trained models require trusted exports from your own Fabric runs. OneLake contents, published dashboards, and private cloud configuration are outside the clone.

## Optional live evidence and related coverage

- **Google Fact Check.** Enable Fact Check Tools API in your Google Cloud project and create a restricted key. Save it in Windows with `.\scripts\configure_api_key.ps1`, or inject `FACT_CHECK_API_KEY` securely into the process environment.
- **GNews.** Create a Free-plan key for the optional fallback when GDELT fails. On Windows run `.\scripts\configure_api_key.ps1 -Provider GNews`, or inject `GNEWS_API_KEY` securely.
- Paste keys only into the hidden prompt or your own secret manager. Keep keys out of chats, Git history, environment files checked into Git, URLs, and screenshots. The local AVeriTeC archive and scoring work without keys.

## Fabric reproduction

Use a Fabric workspace you control. Provision a Lakehouse and attach it to the PySpark notebooks in `fabric/`. Upload the prepared bronze archive, split manifest, review queue, evidence candidates, AVeriTeC JSON, and the local evaluation/BI exports referenced in `fabric/curate.py`. Run `curate(spark)`, then run categorization with `scripts/topics.py` loaded into the notebook. Run the Spark training and optional BERT notebook with their documented dependencies and export model artifacts to the paths shown by the setup checker. BERT also needs a trusted pretrained checkpoint in the format expected by the notebook. Create your own Eventstream and Eventhouse and use `queries/replay.kql` with the verified replay run ID. Power BI's build script expects the corresponding exported results and uses no preconfigured workspace. Set `NEWSCHECK_POWERBI_URL` to your own authorized Power BI report link if desired.

The original experiment trained logistic regression in Spark ML and fine-tuned BERT-Mini on one Fabric Spark worker. On 5,715 held-out ISOT records they scored 98.69% and 99.42% macro-F1 respectively. These metrics describe that historical dataset. See [Architecture](docs/architecture.md) and [Data contracts](docs/database.md).
