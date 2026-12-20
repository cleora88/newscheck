"""Build the enhanced Power BI project from verified local and Fabric outputs."""
import csv
import json
import sqlite3
from contextlib import closing
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "powerbi"
MODEL = OUT / "NewsCheck.SemanticModel"
REPORT = OUT / "NewsCheckEnhanced.Report"
BASE = "https://developer.microsoft.com/json-schemas/fabric/"
TABLES = []
NUMBERS = {"prediction":"int64", "candidate_count":"int64", "rank":"int64", "articles":"int64",
           "decision_score":"double", "clickbait_score":"double", "similarity":"double",
           "macro_f1":"double", "false_positive_rate":"double", "dataset_label":"int64"}
NUMBERS.update(precision='double',recall='double',training_seconds='double',training_rows='int64')

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def table(name, rows, columns):
    def m(value, column):
        if value in (None, ""):
            return "null"
        if column in NUMBERS:
            return str(value)
        return '"'+str(value).replace("#","#(#)").replace('"','""').replace("\n","#(lf)").replace("\r","#(cr)")+'"'
    types = {"int64":"Int64.Type","double":"number"}
    expression = ["let", "Source = #table(type table [" + ", ".join(
        f'{column} = {types.get(NUMBERS.get(column), "text")}' for column in columns) + "], {"]
    expression.extend("{" + ", ".join(m(row.get(column), column) for column in columns) + "}" +
                      ("," if i < len(rows)-1 else "") for i,row in enumerate(rows))
    expression += ["})", "in", "Source"]
    result = {"name": name, "columns":[{"name":col,"sourceColumn":col,"dataType":NUMBERS.get(col,"string"),
                                        "summarizeBy":"none"} for col in columns],
              "partitions":[{"name":name,"mode":"import","source":{"type":"m","expression":expression}}]}
    TABLES.append(result)
    return result

def measures(entity, definitions):
    entity["measures"] = [{"name":name,"expression":expression,"formatString":fmt}
                           for name,expression,fmt in definitions]

def doc(path, family, value, version="2.0.0"):
    write(REPORT/"definition"/path, {"$schema":BASE+f"item/report/definition/{family}/{version}/schema.json",**value})

def literal(value):
    return {"expr":{"Literal":{"Value": "'"+value.replace("'","''")+"'"}}}

def color(hex_code):
    return {"solid":{"color":literal(hex_code)}}

def visual(page, name, kind, bounds, roles, title, accent="#167D8D"):
    x,y,w,h=bounds
    state={}
    for role, fields in roles.items():
        state[role]={"projections":[{"field":{typ:{"Expression":{"SourceRef":{"Entity":entity}},
                                                  "Property":prop}},
                                    "queryRef":entity+"."+prop} for entity,prop,typ in fields]}
    containers = {
        "title": [{"properties": {
            "show": {"expr": {"Literal": {"Value": "true"}}},
            "text": literal(title), "fontColor": color(accent)}}],
        "background": [{"properties": {
            "show": {"expr": {"Literal": {"Value": "true"}}},
            "color": color("#FFFFFF"),
            "transparency": {"expr": {"Literal": {"Value": "0D"}}}}}]
    }
    doc(f"pages/{page}/visuals/{name}/visual.json", "visualContainer", {
        "name": name,
        "position": {"x": x, "y": y, "z": 0, "width": w, "height": h, "tabOrder": y+x},
        "visual": {"visualType": kind, "query": {"queryState": state},
                   "objects": {"dataPoint": [{"properties": {"defaultColor": color(accent)}}]},
                   "visualContainerObjects": containers}
    })

def field(entity, prop, kind="Column"):
    return (entity,prop,kind)

def page(name, title, height=1000):
    background = [{"properties": {
        "color": color("#EEF4F7"),
        "transparency": {"expr": {"Literal": {"Value": "0D"}}}
    }}]
    doc(f"pages/{name}/page.json", "page", {
        "name": name, "displayName": title, "displayOption": "FitToPage",
        "width": 1440, "height": height, "objects": {"background": background}
    }, version="1.0.0")


def main():
    TABLES.clear()
    full_queue=read(ROOT/"data/enriched/review_queue.csv")
    database=ROOT/'data/enriched/editorial.sqlite'
    reviewed={}
    if database.exists():
        with closing(sqlite3.connect(database)) as connection:
            reviewed=dict(connection.execute('SELECT article_id,decision FROM decisions'))
    for row in full_queue:row['review_status']=reviewed.get(row['article_id'],'Pending')
    queue=[r for r in full_queue if r["split"]=="replay"]
    ids={r["article_id"] for r in queue}
    evidence=[r for r in read(ROOT/"data/enriched/evidence_candidates.csv") if r["article_id"] in ids]
    q=table("Review",queue,["article_id","title","excerpt","published_date","decision_score","clickbait_score",
                           "clickbait_status","priority","reason","evidence_status","candidate_count",
                           "review_status","evidence_url","prediction","topic"])
    measures(q,[("Articles","COUNTROWS(Review)","0"),
                ("Flagged articles","SUM(Review[prediction])","0"),
                ("Candidate evidence","CALCULATE(COUNTROWS(Review),Review[evidence_status]=\"Candidate found\")","0"),
                ("Clickbait flags","CALCULATE(COUNTROWS(Review),Review[clickbait_score]>=0.5)","0")])
    e=table("Evidence",evidence,["article_id","claim","claim_date","verdict","url","similarity","match_status"])
    for col in e["columns"]:
        if col["name"]=="url": col["dataCategory"]="WebUrl"
    for col in q["columns"]:
        if col["name"]=="evidence_url": col["dataCategory"]="WebUrl"
    f=table("FactChecks",read(ROOT/"data/local-two-source/bi/fact_checks.csv"),["publisher","verdict","url"])
    measures(f,[("Published checks","COUNTROWS(FactChecks)","0")])
    cloud_results=ROOT/'data/cloud/spark_training_results.json'
    current=json.loads(cloud_results.read_text()) if cloud_results.exists() else None
    if current:
        matrix=current['held_out_test']['confusion_matrix']
        confusion=[{'dataset_label':label,'prediction':pred,'articles':matrix[label][pred]} for label in [0,1] for pred in [0,1]]
    else:confusion=read(ROOT/"data/local-two-source/bi/test_confusion.csv")
    t=table("Test",confusion,["dataset_label","prediction","articles"])
    measures(t,[("Test articles","SUM(Test[articles])","0"),
                ("Test false-positive rate","DIVIDE(CALCULATE(SUM(Test[articles]),REMOVEFILTERS(Test),Test[dataset_label]=0,Test[prediction]=1),CALCULATE(SUM(Test[articles]),REMOVEFILTERS(Test),Test[dataset_label]=0))","0.00%")])
    model_rows=[]
    if current:
        for name,metrics in current['validation'].items():
            model_rows.append({'model':'Spark / '+name,'training_engine':'Spark ML / Fabric',
                'macro_f1':metrics['macro_f1'],'false_positive_rate':metrics['false_positive_rate'],
                'precision':metrics['precision'],'recall':metrics['recall'],'training_seconds':metrics['training_seconds'],
                'training_rows':sum(current['balanced_training_counts'].values())})
        bert_path=ROOT/'data/cloud/bert_training_results.json'
        if bert_path.exists():
            bert=json.loads(bert_path.read_text());m=bert['validation']
            model_rows.append({'model':'Spark / BERT-Mini','training_engine':bert['engine'],'macro_f1':m['macro_f1'],
              'false_positive_rate':m['false_positive_rate'],'precision':m['precision'],'recall':m['recall'],
              'training_seconds':bert['training_seconds'],'training_rows':bert['training_rows']})
    else:
        model_rows=[dict(r,training_engine='Local baseline',precision='',recall='',training_seconds='',training_rows='')
                    for r in read(ROOT/"data/local-two-source/bi/model_comparison.csv")]
    mods=table("Models",model_rows,["model","training_engine","macro_f1","false_positive_rate","precision","recall","training_seconds","training_rows"])
    measures(mods,[("Validation Macro F1","MAX('Models'[macro_f1])","0.00%")])
    latest=ROOT/"data/fabric-verification/enriched-replay-results.json"
    if latest.exists():
        result=json.loads(latest.read_text())['results'][0]['result']
        cloud=next(p for p in result if p.get('TableKind')=='PrimaryResult')['Rows']
    else:
        cloud=json.loads((ROOT/"data/fabric-verification/replay-results.json").read_text(encoding="utf-8-sig"))[0]["result"][0]["Rows"]
    time=table("ArrivalWindows",[{"window":r[0],"articles":r[1]} for r in cloud],["window","articles"])
    measures(time,[("Arrivals","SUM(ArrivalWindows[articles])","0")])
    quality_path=ROOT/"data/enriched/batch_quality.csv"
    if not quality_path.exists():
        raise FileNotFoundError("Export the verified Spark quality table before building BI")
    quality_rows=read(quality_path)
    optimization=ROOT/'data/cloud/batch_optimization.json'
    if optimization.exists():
        batch=json.loads(optimization.read_text())
        quality_rows.extend([
            {'metric':'Latest incremental run: changed rows','articles':batch['first_run_changed_rows']},
            {'metric':'Unchanged rerun: changed rows','articles':batch['unchanged_rerun_changed_rows']},
        ])
    quality=table("BatchQuality",quality_rows,["metric","articles"])
    measures(quality,[("Records","SUM(BatchQuality[articles])","0")])
    counts={}
    for row in full_queue:
        key=(row["priority"],row["evidence_status"])
        counts[key]=counts.get(key,0)+1
    profile=table("BatchProfile",[{"priority":p,"evidence_status":e,"articles":n} for (p,e),n in counts.items()],
                  ["priority","evidence_status","articles"])
    measures(profile,[("Batch queue records","SUM(BatchProfile[articles])","0")])
    topic_counts=Counter((r.get('topic','Uncategorized'),r['published_date'][:7] or 'Unknown',r['split'],r['priority']) for r in full_queue)
    topics=table('Topics',[dict(zip(['topic','month','split','priority','articles'],[*key,n])) for key,n in sorted(topic_counts.items())],
                 ['topic','month','split','priority','articles'])
    measures(topics,[('Topic articles','SUM(Topics[articles])','0')])
    decisions=Counter(r['review_status'] for r in full_queue)
    decisions=Counter(reviewed.get(r['article_id'],'Pending') for r in full_queue)
    outcomes=table('ReviewOutcomes',[{'review_status':k,'articles':v} for k,v in decisions.items()],['review_status','articles'])
    measures(outcomes,[('Review records','SUM(ReviewOutcomes[articles])','0')])
    model={"name":"NewsCheck","compatibilityLevel":1601,
           "model":{"culture":"en-US","defaultPowerBIDataSourceVersion":"powerBI_V3","tables":TABLES,
                    "relationships":[{"name":"ArticleEvidence","fromTable":"Evidence","fromColumn":"article_id",
                                      "toTable":"Review","toColumn":"article_id","crossFilteringBehavior":"oneDirection"}]}}
    write(MODEL/"model.bim",model)
    write(MODEL/"definition.pbism",{"version":"1.0"})
    write(REPORT/"definition.pbir",{"$schema":BASE+"item/report/definitionProperties/2.0.0/schema.json",
          "version":"4.0","datasetReference":{"byPath":{"path":"../NewsCheck.SemanticModel"}}})
    write(OUT/"NewsCheckEnhanced.pbip",{"$schema":BASE+"pbip/pbipProperties/1.0.0/schema.json",
          "version":"1.0","artifacts":[{"report":{"path":"NewsCheckEnhanced.Report"}}]})
    doc("version.json","versionMetadata",{"version":"2.0.0"},"1.0.0")
    doc("report.json","report",{"themeCollection":{}})
    doc("pages/pages.json","pagesMetadata",{"pageOrder":["Overview","Topics","ModelResults","ReviewQueue","BatchQuality"],
                                           "activePageName":"Overview"},"1.0.0")
    page("Overview","NewsCheck | Overview")
    visual("Overview","Flags","cardVisual",(20,15,300,125),{"Data":[field("Review","Flagged articles","Measure")]},"Credibility model flags", "#A33A39")
    visual("Overview","Clickbait","cardVisual",(340,15,300,125),{"Data":[field("Review","Clickbait flags","Measure")]},"Clickbait headline flags","#70549A")
    visual("Overview","Errors","cardVisual",(660,15,300,125),{"Data":[field("Test","Test false-positive rate","Measure")]},"Held-out test false positives")
    visual("Overview","EvidenceCard","cardVisual",(980,15,440,125),{"Data":[field("Review","Candidate evidence","Measure")]},"Articles with candidate evidence")
    visual("Overview","PriorityFilter","slicer",(20,155,690,100),{"Values":[field("Review","priority")]},"Filter by review priority")
    visual("Overview","EvidenceFilter","slicer",(730,155,690,100),{"Values":[field("Review","evidence_status")]},"Filter by evidence availability")
    visual("Overview","Priority","barChart",(20,275,690,330),{"Category":[field("Review","priority")],"Y":[field("Review","Articles","Measure")]},"Replay queue by priority","#B36B00")
    visual("Overview","Arrival","lineChart",(730,275,690,330),{"Category":[field("ArrivalWindows","window")],"Y":[field("ArrivalWindows","Arrivals","Measure")]},"Verified Eventhouse replay windows")
    visual("Overview","Verdicts","barChart",(20,625,690,350),{"Category":[field("FactChecks","verdict")],"Y":[field("FactChecks","Published checks","Measure")]},"Published archive verdicts")
    visual("Overview","Confusion","pivotTable",(730,625,690,350),{"Rows":[field("Test","dataset_label")],"Columns":[field("Test","prediction")],"Values":[field("Test","Test articles","Measure")]},"ISOT test | 0 real-labeled, 1 fake-labeled")
    page("ReviewQueue","Article review | Evidence candidates",1100)
    visual("ReviewQueue","ArticleSelect","slicer",(20,15,1400,110),{"Values":[field("Review","title")]},"Select an article to inspect")
    visual("ReviewQueue","Queue","tableEx",(20,145,1400,350),{"Values":[field("Review",c) for c in ("title","priority","reason","clickbait_status","evidence_status","review_status")]},"Replay review queue")
    visual("ReviewQueue","Excerpt","tableEx",(20,515,1400,220),{"Values":[field("Review",c) for c in ("title","published_date","excerpt")]},"Article context")
    visual("ReviewQueue","CandidateTable","tableEx",(20,755,1400,320),{"Values":[field("Evidence",c) for c in ("claim","claim_date","verdict","similarity","url","match_status")]},"Lexical candidates | verify claim, entities, date and context")
    page("BatchQuality","Batch processing | Quality and models")
    visual("BatchQuality","Quality","barChart",(20,20,690,450),{"Category":[field("BatchQuality","metric")],"Y":[field("BatchQuality","Records","Measure")]},"Spark quality checks","#397078")
    visual("BatchQuality","ModelComparison","barChart",(730,20,690,450),{"Category":[field("Models","model")],"Y":[field("Models","Validation Macro F1","Measure")]},"Measured validation comparison | training engine in model names")
    visual("BatchQuality","AllPriority","barChart",(20,490,690,480),{"Category":[field("BatchProfile","priority")],"Y":[field("BatchProfile","Batch queue records","Measure")]},"All cleaned articles by review priority","#B36B00")
    visual("BatchQuality","AllEvidence","barChart",(730,490,690,480),{"Category":[field("BatchProfile","evidence_status")],"Y":[field("BatchProfile","Batch queue records","Measure")]},"Archive candidate availability")
    page('Topics','Topics | Trends and review workload')
    visual('Topics','TopicFilter','slicer',(20,20,690,120),{'Values':[field('Topics','topic')]},'Filter content-derived topic')
    visual('Topics','PartitionFilter','slicer',(730,20,690,120),{'Values':[field('Topics','split')]},'Filter partition')
    visual('Topics','TopicCounts','barChart',(20,160,690,380),{'Category':[field('Topics','topic')],'Y':[field('Topics','Topic articles','Measure')]},'Which topics dominate our historical dataset?','#70549A')
    visual('Topics','TopicTrend','lineChart',(730,160,690,380),{'Category':[field('Topics','month')],'Y':[field('Topics','Topic articles','Measure')]},'Historical publication volume by month')
    visual('Topics','TopicPriority','barChart',(20,560,690,400),{'Category':[field('Topics','priority')],'Y':[field('Topics','Topic articles','Measure')]},'Where is review workload concentrated?','#B36B00')
    visual('Topics','ReviewOutcomes','barChart',(730,560,690,400),{'Category':[field('ReviewOutcomes','review_status')],'Y':[field('ReviewOutcomes','Review records','Measure')]},'Actual recorded review outcomes')
    page('ModelResults','Models | Performance and provenance')
    visual('ModelResults','Comparison','barChart',(20,20,1400,400),{'Category':[field('Models','model')],'Y':[field('Models','Validation Macro F1','Measure')]},'Same article partitions | BERT uses first 128 tokens')
    visual('ModelResults','Details','tableEx',(20,440,1400,520),{'Values':[field('Models',c) for c in ['model','training_engine','macro_f1','precision','recall','false_positive_rate','training_seconds','training_rows']]},'Measured experiment results | no live-news accuracy assumed')
    print("Built five-page Power BI project with topics, training provenance and review outcomes.")

if __name__=="__main__":
    main()
