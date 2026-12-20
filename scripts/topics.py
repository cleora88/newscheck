"""Auditable topic annotations from content only; never use truth labels or source subjects."""
import re

TOPIC_RULES={
 'Politics':r'\b(trump|clinton|congress|senate|republican|democrat|election|ballot|campaign|white house)\b',
 'World affairs':r'\b(syria|iraq|iran|russia|china|korea|nato|united nations|brexit|refugee|diplomat|ceasefire|embassy)\b',
 'Economy and business':r'\b(economy|economic|bank|stocks|market|trade|tariff|inflation|budget|tax|business|company|companies|oil prices)\b',
 'Society':r'\b(police|school|education|student|court|crime|prison|religion|church|protest|immigration|civil rights)\b',
 'Science and health':r'\b(science|scientist|climate|vaccine|health|hospital|medical|disease|researcher|space|nasa|technology)\b'}


def topic_annotation(title,body=''):
    title=title.casefold();body=body[:5000].casefold()
    scores={name:3*len(re.findall(pattern,title))+len(re.findall(pattern,body))
            for name,pattern in TOPIC_RULES.items()}
    ranked=sorted(scores.items(),key=lambda x:(-x[1],x[0]));best,score=ranked[0]
    ambiguous=score==0 or (ranked[1][1]>0 and score-ranked[1][1]<2)
    return {'topic':'Other / uncertain' if ambiguous else best,'topic_score':score,
            'topic_method':'content_rules_v1','topic_review_status':'Needs human review'}
