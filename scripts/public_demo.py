"""Public, read-only article analysis using the Fabric Spark model exports."""
import json
from pathlib import Path

import streamlit as st

from inference import Analyzer

st.set_page_config(page_title='NewsCheck | Article analysis')
st.title('NewsCheck')
st.caption('English news analysis · Models trained in Microsoft Fabric Spark')
st.info('Use model flags and candidate fact checks to prioritize human review.')

@st.cache_resource
def load_model():
    return Analyzer(public_demo=True)

def fill_example():
    sample = json.loads((Path(__file__).parent/'demo_article.json').read_text(encoding='utf-8'))
    st.session_state.headline = sample['title']
    st.session_state.body = sample['text']

st.button('Load held-out example', on_click=fill_example)
with st.form('article'):
    title = st.text_input('English headline', key='headline', max_chars=2000)
    body = st.text_area('Article body', key='body', max_chars=100000, height=190)
    analyze = st.form_submit_button('Analyze article', type='primary')
if analyze:
    try:
        result = load_model().predict(title, body)
    except ValueError as error:
        st.error(str(error))
    else:
        st.subheader(result['priority'])
        st.write(result['reason'])
        topic, flag, clickbait = st.columns(3)
        topic.metric('Topic', result['topic'])
        flag.metric('Credibility flag', 'Flagged' if result['credibility_flag'] else 'Unflagged')
        clickbait.metric('Clickbait score', f"{result['clickbait_score']:.2f}")
        st.subheader('Candidate fact checks')
        if not result['candidates']:
            st.write('No matching claim found in the archive.')
        for item in result['candidates']:
            st.write(item['claim'])
            st.caption(f"Published rating: {item['verdict']} · Similarity {item['similarity']:.2f}")
            if item['url'].startswith(('https://', 'http://')):
                st.link_button('Read published fact check', item['url'])
        st.caption('Verify the claim, date, and context before drawing a conclusion.')
