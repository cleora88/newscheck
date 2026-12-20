"""Land the actual public headline corpus for final Spark clickbait training."""
import gzip,json
from prepare import ROOT,normalize
from fabric_client import Fabric


def main():
    target=ROOT/'data/enriched/clickbait_raw.jsonl.gz';n=0
    with gzip.open(target,'wt',encoding='utf-8') as out:
        for label,name in [(1,'clickbait_data.gz'),(0,'non_clickbait_data.gz')]:
            with gzip.open(ROOT/'data/clickbait'/name,'rt',encoding='utf-8') as source:
                for line in source:
                    text=normalize(line)
                    if text:out.write(json.dumps({'headline':text,'label':label})+'\n');n+=1
    print('Original nonblank headlines:',n,flush=True);c=Fabric()
    try:c.upload(target)
    finally:c.close()


if __name__=='__main__':main()
