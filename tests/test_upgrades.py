import unittest,tempfile,json,sys
from unittest.mock import patch,Mock
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from topics import topic_annotation
import search_evidence
from inference import Analyzer


class UpgradeChecks(unittest.TestCase):
    def test_topic_content_and_uncertainty(self):
        self.assertEqual(topic_annotation('Congress election ballot','')['topic'],'Politics')
        self.assertEqual(topic_annotation('Hospital medical vaccine','')['topic'],'Science and health')
        self.assertEqual(topic_annotation('Unrelated words','')['topic'],'Other / uncertain')
        self.assertEqual(topic_annotation('Congress hospital','')['topic'],'Other / uncertain')

    def test_http_cache_and_provider_separation(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(search_evidence,'CACHE',Path(folder)/'cache.sqlite'):
            response=Mock(ok=True);response.json.return_value={'claims':[{'text':'Actual returned claim'}]}
            with patch.object(search_evidence.requests,'get',return_value=response) as call:
                first,a=search_evidence.cached_request('test','claim','https://example.com',{'query':'claim'})
                second,b=search_evidence.cached_request('test','claim','https://example.com',{'query':'claim'})
                self.assertEqual(first,second);self.assertFalse(a['cache_hit']);self.assertTrue(b['cache_hit']);self.assertEqual(call.call_count,1)
                search_evidence.cached_request('other','claim','https://example.com',{'query':'claim'})
                self.assertEqual(call.call_count,2)

    def test_provider_failure_is_not_cached_or_claimed_true(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(search_evidence,'CACHE',Path(folder)/'cache.sqlite'):
            response=Mock(ok=False,status_code=429)
            with patch.object(search_evidence.requests,'get',return_value=response):
                with self.assertRaisesRegex(RuntimeError,'429'):search_evidence.cached_request('test','claim','https://example.com',{})

    def test_missing_key_is_explicit(self):
        with patch.object(search_evidence,'fact_check_key',return_value=None):
            with self.assertRaisesRegex(ValueError,'configure_api_key'):search_evidence.search_claim('climate change',live=True)

    def test_exported_linear_feature_math(self):
        engine=Analyzer.__new__(Analyzer);engine.vocab={'hello':0,'world':1,'hello world':2}
        engine.spark={'idf':[1,2,3],'coefficients':[.5,.25,1],'intercept':-1}
        self.assertAlmostEqual(engine.spark_score('Hello, world!'),3)

    @unittest.skipUnless((ROOT/'data/cloud/spark_test_predictions.json').exists(),'Cloud result not downloaded yet')
    def test_exported_spark_predictions_match_reference(self):
        from run_local import load_articles
        cloud=json.loads((ROOT/'data/cloud/spark_test_predictions.json').read_text());expected={r['article_id']:int(r['prediction']) for r in cloud[:100]}
        engine=Analyzer();from train_local import model_text
        seen=0
        for row in load_articles(ROOT/'data/prepared'):
            if row['id'] in expected:
                self.assertEqual(int(engine.spark_score(model_text(row,True))>0),expected[row['id']]);seen+=1
        self.assertEqual(seen,100)


if __name__=='__main__':unittest.main()
