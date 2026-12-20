"""Presentation frontend. Run: python -m streamlit run scripts/streamlit_app.py"""
import sys,json,time,sqlite3,os
from contextlib import closing
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streamlit as st
import pandas as pd
from prepare import ROOT
from run_local import load_articles
from inference import Analyzer
from search_evidence import search_claim,related_news
from credentials import fact_check_key
from review_queue import sync,DB

st.set_page_config(page_title='NewsCheck',page_icon='📰',layout='wide')
st.title('NewsCheck')
st.caption('News credibility signals · Topics · Clickbait · Published evidence · Spark training')

@st.cache_data
def load_csv(path,stamp):return pd.read_csv(path).fillna('')
def frame(path):return load_csv(str(path),path.stat().st_mtime_ns)
@st.cache_resource
def analyzer(stamp):return Analyzer()
def resource_version():return tuple((p.name,p.stat().st_mtime_ns) for p in (ROOT/'data/cloud').glob('*.json'))
@st.cache_data
def article_statistics(version):
    return pd.DataFrame(
        (row['id'], int(row['label']), len(row['text'].split()))
        for row in load_articles(ROOT/'data/prepared')
    ).set_axis(['article_id', 'label', 'words'], axis=1)

def saved_check(name):
    path = ROOT/'data/fabric-verification'/name
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}

def load_demo_article():
    article = next(row for row in load_articles(ROOT/'data/prepared') if row['id']=='isot-10')
    st.session_state.headline_input = article['title']
    st.session_state.body_input = article['text']
    for key in ('analysis', 'live_results', 'news_results'):
        st.session_state.pop(key, None)

queue_path = ROOT/'data/enriched/review_queue.csv'
if not queue_path.exists() or not DB.exists():
    st.info('Finish the local preparation steps in README.md and run the setup check.')
    st.stop()
engine=analyzer(resource_version())
queue=frame(queue_path)
reports={}
for name,file in [('Spark','data/cloud/spark_training_results.json'),('BERT','data/cloud/bert_training_results.json'),
                  ('Local baseline','data/prepared/model_results.json')]:
    p=ROOT/file
    if p.exists():reports[name]=json.loads(p.read_text())
tabs=st.tabs(['Analyze','Explore data','Models and training','Monitoring and BI','Evidence and review','Architecture'])

def show_candidates(rows):
    if not rows:st.info('No candidate in this small archive. This does not establish truth.');return
    for row in rows:
        with st.expander(row.get('claim','Published claim')):
            st.write(row.get('verdict',''));st.caption(f"Claim date: {row.get('claim_date','Unknown')} · lexical similarity {float(row.get('similarity',0)):.3f}")
            if str(row.get('url','')).startswith(('http://','https://')):st.link_button('Read original fact check',row['url'])
            st.warning('Candidate only: verify the exact claim, entities, dates and context.')

with tabs[0]:
    st.warning('Model signals prioritize human review. Clickbait does not imply falsehood; a similar fact check is not proof.')
    options=engine.available()
    selected=st.selectbox('Model',options)
    st.markdown('**Find an English article to test**')
    world, technology, science = st.columns(3)
    world.link_button('The Guardian | World news', 'https://www.theguardian.com/world')
    technology.link_button('The Guardian | Technology', 'https://www.theguardian.com/uk/technology')
    science.link_button('NASA | News releases', 'https://www.nasa.gov/news-release/')
    st.caption('Open a story, then paste its headline and body into the fields below.')
    st.button('Load held-out demo article', on_click=load_demo_article)
    with st.form('analysis_input_form'):
        title=st.text_input('English headline',max_chars=2000,key='headline_input');body=st.text_area('Full article body',height=240,max_chars=100000,key='body_input')
        submitted=st.form_submit_button('Analyze article',type='primary')
    if submitted:
        try:
            with st.spinner('Running saved models…'):result=engine.predict(title,body,selected)
            st.session_state.pop('live_results',None);st.session_state.pop('news_results',None)
            st.session_state['analysis']=(title,body,result)
        except ValueError as error:st.error(str(error))
    if 'analysis' in st.session_state:
        title,body,result=st.session_state['analysis'];st.subheader(result['priority']);st.write(result['reason'])
        cols=st.columns(4)
        cols[0].metric('Topic',result['topic']);cols[1].metric('Credibility signal','Flagged' if result['credibility_flag'] else 'Unflagged')
        cols[2].metric('Clickbait score',f"{result['clickbait_score']:.3f}");cols[3].metric('Response time',f"{result['response_ms']:.1f} ms")
        st.caption(f"Model: {result['model']} · trained using {result['training_engine']} · SVM/logit margin {result['decision_score']:.3f} (not a probability) · cache hit: {result['cache_hit']}")
        st.caption('Separate clickbait classifier: '+result['clickbait_engine']+' · topic annotations need human review.')
        st.subheader('Archive candidates');show_candidates(result['candidates'])
        st.caption('Your full article text is processed locally and is not saved. External searches send the query you choose. Related coverage may use GNews if GDELT is unavailable.')
        query=st.text_input('Claim to search externally',value=title)
        left,right=st.columns(2)
        if left.button('Search Google fact checks',disabled=not bool(fact_check_key())):
            try:
                found=search_claim(query,live=True);st.session_state['live_results']=found
            except (RuntimeError,ValueError) as error:st.error(str(error))
        if right.button('Find related English coverage'):
            try:st.session_state['news_results']=related_news(query)
            except (RuntimeError, ValueError) as error:
                if 'GDELT returned HTTP 429' in str(error):
                    st.warning('The related coverage provider is rate-limiting requests. Try again in a minute. You can still use Google Fact Check or the local archive.')
                else:
                    st.error(str(error))
        if not fact_check_key():st.info('Google API key not configured. Run scripts/configure_api_key.ps1 locally; no key is shown here.')
        if 'live_results' in st.session_state:
            found=st.session_state['live_results'];st.caption('Google query: '+found['query']+' · '+str(found['live_metadata']))
            for claim in found['published_api_claims']:
                st.write(claim.get('text',''))
                for review in claim.get('claimReview',[]):
                    st.write(review.get('publisher',{}).get('name',''),review.get('textualRating',''))
                    if review.get('url','').startswith(('http://','https://')):st.link_button('Published review',review['url'])
            if not found['published_api_claims']:st.info('No published fact checks matched this query. Try a shorter phrase that states one specific claim from the article.')
        if 'news_results' in st.session_state:
            coverage = st.session_state['news_results']
            st.caption(f"Coverage via {coverage.get('provider', 'GDELT')} · {coverage['query']}")
            st.dataframe(st.session_state['news_results']['articles'],hide_index=True)

with tabs[1]:
    cols=st.columns(3);cols[0].metric('Original articles',44898);cols[1].metric('Cleaned articles',len(queue));cols[2].metric('Reserved replay',100)
    st.caption('Real public English news. Topics are rule annotations needing human review; they do not change original truth labels.')
    topic=st.selectbox('Topic',['All']+sorted(queue.topic.unique().tolist()))
    split=st.selectbox('Partition',['All','train','validation','test','replay'])
    mask=pd.Series(True,index=queue.index)
    if topic!='All':mask&=queue.topic==topic
    if split!='All':mask&=queue.split==split
    chosen=queue[mask]
    st.subheader('Dataset statistics')
    sources = [ROOT/'data/raw'/name for name in ('True.csv', 'Fake.csv')]
    manifest = ROOT/'data/prepared/model_split_manifest.csv'
    stats = article_statistics(tuple(path.stat().st_mtime_ns for path in [*sources, manifest]))
    raw = [len(frame(path)) for path in sources]
    cleaned = stats.label.value_counts().reindex([0, 1], fill_value=0).tolist()
    st.dataframe(pd.DataFrame({
        'Dataset label': ['Real-labeled (0)', 'Fake-labeled (1)'],
        'Raw': raw, 'Curated': cleaned, 'Excluded during cleaning': [a-b for a,b in zip(raw,cleaned)],
    }), hide_index=True)
    filtered = chosen.merge(stats, on='article_id')
    counts = pd.crosstab(filtered.split, filtered.label).reindex(columns=[0,1], fill_value=0)
    counts.columns = ['Real-labeled', 'Fake-labeled']
    st.caption('The tables above summarize the source and curated datasets. Partition counts and article statistics below follow the selected filters.')
    st.dataframe(counts.assign(Total=counts.sum(axis=1)))
    if not filtered.empty:
        dates = pd.to_datetime(filtered.published_date, errors='coerce', format='mixed')
        words = filtered.words
        st.write(f'Article length in words · min {words.min():,} · median {words.median():,.0f} · max {words.max():,}')
        if dates.notna().any():
            st.write(f'Publication dates · {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}')
        st.write(f'Missing or unparseable dates · {dates.isna().sum():,}')
    else:
        st.info('No articles match the selected filters.')
    st.bar_chart(chosen.groupby('topic').size());st.dataframe(chosen[['article_id','title','topic','split','priority','topic_review_status']],hide_index=True)
    st.caption('Use held-out test/replay articles for a demonstration. The original source files remain in data/raw.')

with tabs[2]:
    st.subheader('Training provenance and measured results')
    if 'Spark' in reports:
        columns=st.columns(2)
        columns[0].metric('Batch model test macro-F1',f"{reports['Spark']['held_out_test']['macro_f1']:.2%}")
        if 'BERT' in reports:
            columns[1].metric('BERT-Mini test macro-F1',f"{reports['BERT']['held_out_test']['macro_f1']:.2%}")
            st.caption('BERT-Mini scored higher on this benchmark. The batch keeps logistic regression for lower inference cost. Both are available for article analysis.')
    rows=[]
    for source,report in reports.items():
        if source=='BERT':
            candidates={'BERT-Mini':report['validation']}
        else:candidates=report['validation']
        for name,metric in candidates.items():
            if name=='majority_baseline':continue
            rows.append({'Model':name,'Training':source,'Validation macro-F1':metric['macro_f1'],
                'False-positive rate':metric['false_positive_rate'],'Training seconds':metric.get('training_seconds',report.get('training_seconds',0))})
    comparison=pd.DataFrame(rows);st.dataframe(comparison,hide_index=True)
    if not comparison.empty:
        chart=comparison.assign(Experiment=comparison['Training']+' / '+comparison['Model'])
        st.bar_chart(chart,x='Experiment',y='Validation macro-F1')
    for source,report in reports.items():
        with st.expander(source+' experiment details'):
            st.json(report)
            if 'held_out_test' in report:st.write('Held-out test confusion matrix (rows: true label; columns: predicted label)');st.dataframe(pd.DataFrame(report['held_out_test']['confusion_matrix'],index=['Real-labeled','Fake-labeled'],columns=['Real prediction','Fake prediction']))
    click_report=ROOT/'data/cloud/spark_clickbait_results.json'
    if click_report.exists():
        with st.expander('Separate Spark clickbait experiment'):st.json(json.loads(click_report.read_text()))
    st.info('Final classical candidates fit with Spark ML. BERT is an additional Spark-executed experiment when its completed results appear above. Local results are historical baselines. BERT uses the first 128 tokens; these benchmarks do not establish accuracy on current publishers.')

with tabs[3]:
    st.subheader('Fabric monitoring')
    st.caption('Saved verification results from the latest recorded runs. This view does not poll Fabric.')
    pipeline = saved_check('enriched-pipeline.json')
    batch = saved_check('batch_optimization.json')
    columns = st.columns(3)
    columns[0].metric('Last recorded pipeline', pipeline.get('status', 'Unavailable'))
    columns[1].metric('Rows scored', batch.get('scored_rows', 'Unavailable'))
    columns[2].metric('Unchanged rerun · rows updated', batch.get('unchanged_rerun_changed_rows', 'Unavailable'))
    st.caption(f"Pipeline start (UTC) · {pipeline.get('startTimeUtc', 'Unavailable')} | End (UTC) · {pipeline.get('endTimeUtc', 'Unavailable')}")
    if batch:
        st.caption(f"Incremental run {batch.get('run_id')} · {batch.get('source_rows', 0):,} source rows · {batch.get('duration_seconds', 0):.1f} seconds")
    replay = saved_check('enriched-replay-results.json')
    if replay.get('results'):
        primary = next((table for table in replay['results'][0]['result'] if table.get('TableKind')=='PrimaryResult'), None)
        if primary and primary['Rows']:
            arrivals = pd.DataFrame(primary['Rows'], columns=[col['ColumnName'] for col in primary['Columns']])
            arrivals['window_utc'] = pd.to_datetime(arrivals['window_utc'], utc=True)
            st.metric('Verified replay arrivals', int(arrivals.articles.sum()))
            st.caption(f"Replay run {replay['run_id']} · arrivals and flags per UTC minute")
            st.line_chart(arrivals, x='window_utc', y=['articles', 'flagged'])
    st.subheader('Batch quality')
    quality_path = ROOT/'data/enriched/batch_quality.csv'
    if quality_path.exists():
        quality = frame(quality_path)
        st.dataframe(quality,hide_index=True)
        st.bar_chart(quality.set_index('metric')['articles'])
    else:
        st.caption('Batch metrics appear after you export a run from your Fabric workspace.')
    for name in ['batch_optimization.json','NewsCheckSparkTraining-job.json','NewsCheckBERTTraining-job.json']:
        p=ROOT/'data/fabric-verification'/name
        if p.exists():
            with st.expander(name):st.json(json.loads(p.read_text()))
    powerbi_url = os.environ.get('NEWSCHECK_POWERBI_URL', '')
    if powerbi_url.startswith('https://app.powerbi.com/'):
        st.link_button('Open your Power BI report', powerbi_url)
    st.caption('Power BI remains a separate required report. Its imported snapshot refreshes on demand. Model retraining is independent of daily batch scoring.')

with tabs[4]:
    st.subheader('Editorial review')
    priority=st.selectbox('Priority',['All']+sorted(queue.priority.unique()))
    items=queue if priority=='All' else queue[queue.priority==priority]
    review_search=st.text_input('Find a review article by headline')
    if review_search:items=items[items.title.str.contains(review_search,case=False,regex=False)]
    labels=dict(zip(items.article_id,items.title))
    st.caption(f'{len(items):,} matches; selector shows the first 200. Refine the search to find another article.')
    if items.empty:
        st.info('No matching articles.');st.stop()
    article=st.selectbox('Article',items.article_id.head(200).tolist(),format_func=lambda key:labels[key])
    row=queue[queue.article_id==article].iloc[0];st.write(row['excerpt']);st.caption(row['topic']+' · '+row['reason'])
    candidates=frame(ROOT/'data/enriched/evidence_candidates.csv');show_candidates(candidates[candidates.article_id==article].to_dict('records'))
    with closing(sqlite3.connect(DB)) as db:
        current=db.execute('SELECT decision FROM decisions WHERE article_id=?',(article,)).fetchone()
    st.write('Current decision:',current[0] if current else 'Pending')
    decision=st.selectbox('Your review action',['escalated','dismissed','evidence_checked'])
    if st.button('Save actual review decision'):
        from datetime import datetime,timezone
        with closing(sqlite3.connect(DB)) as db:
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('INSERT INTO decisions VALUES(?,?,?) ON CONFLICT(article_id) DO UPDATE SET decision=excluded.decision,reviewed_utc=excluded.reviewed_utc',(article,decision,datetime.now(timezone.utc).isoformat()))
            db.commit()
        st.success('Saved locally. No automatic change to training labels or published verdicts.')

with tabs[5]:
    st.code('Public CSV + fact-check JSON → Fabric batch pipeline → OneLake → Spark bronze/silver/gold → Power BI\nHeld-out historical replay → Eventstream → Eventhouse → KQL\nSpark ML / Spark-executed BERT → tracked models → saved predictions → Streamlit\nExplicit Google/GDELT query → cached evidence candidates → human review')
    st.markdown((ROOT/'docs/architecture.md').read_text())
    st.caption('Four credibility baselines, a separate clickbait classifier, and pretrained BERT have different roles. No model or API is a universal truth verifier.')
