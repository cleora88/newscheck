"""Render the project architecture from its documented components."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

root=Path(__file__).resolve().parents[1]
fig,ax=plt.subplots(figsize=(15,9));fig.patch.set_facecolor('#eff5f8');ax.set(xlim=(0,15),ylim=(0,9));ax.axis('off')
ax.text(.5,8.55,'NewsCheck | Project architecture',fontsize=24,weight='bold',color='#123c50')
ax.text(.5,8.1,'Public historical English news · content topics · review signals · published evidence',fontsize=12,color='#446078')
boxes={
 'sources':(.5,5.9,2.6,1.3,'Public sources\nISOT CSV · AVeriTeC JSON\nPublic clickbait headlines','#167d8d'),
 'batch':(4,5.9,2.6,1.3,'On-demand batch\nFabric pipeline → OneLake\nRaw / bronze → silver Delta','#167d8d'),
 'spark':(7.5,5.9,3,1.3,'Fabric Spark\nTopics · four ML candidates\nBERT on a Spark worker','#167d8d'),
 'gold':(11.4,5.9,3,1.3,'Gold Delta / MLflow\nVersioned saved models\nInference + Delta MERGE','#167d8d'),
 'replay':(.5,3.3,3,1.3,'Reserved historical replay\n100 unseen articles, 50/50\nCurrent arrival timestamps','#70549a'),
 'stream':(4.5,3.3,3,1.3,'Eventstream → Eventhouse\nContinuous during demo\nKQL arrival / workload windows','#70549a'),
 'bi':(8.5,3.3,3,1.3,'Power BI · five pages\nOverview · topics · models\nReview queue · batch quality','#167d8d'),
 'ui':(8.5,.7,3,1.3,'Streamlit + local API\nSaved-model inference\nModel results / human review','#167d8d'),
 'api':(4.5,.7,3,1.3,'Optional external retrieval\nGoogle fact checks / GDELT\nExplicit query → TTL cache','#b36b00'),
 'sql':(.5,.7,3,1.3,'Editorial stores\nSQLite / Fabric SQL\nActual review decisions','#b36b00')}
for x,y,w,h,label,color in boxes.values():
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.02,rounding_size=.12',facecolor='white',edgecolor=color,linewidth=1.8))
 ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=10,color='#15354a',linespacing=1.7)
def arrow(start,end):ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=15,color='#65818f',linewidth=1.5))
arrow((3.1,6.55),(4,6.55));arrow((6.6,6.55),(7.5,6.55));arrow((10.5,6.55),(11.4,6.55))
arrow((1.8,5.9),(1.8,4.6));arrow((3.5,3.95),(4.5,3.95));arrow((7.5,3.95),(8.5,3.95))
arrow((12.9,5.9),(10,4.6));arrow((12.9,5.9),(11.5,1.85));arrow((7.5,1.35),(8.5,1.35))
arrow((8.6,.7),(8.6,.45));arrow((8.6,.45),(2,.45));arrow((2,.45),(2,.7))
ax.text(.5,.18,'Labels ≠ model flags ≠ clickbait ≠ published verdicts. Evidence candidates require human verification. Stop compute and remove temporary replay after use.',fontsize=10,color='#446078')
folder=root/'docs';folder.mkdir(exist_ok=True)
fig.savefig(folder/'architecture.png',dpi=180,bbox_inches='tight',facecolor=fig.get_facecolor())
fig.savefig(folder/'architecture.pdf',bbox_inches='tight',facecolor=fig.get_facecolor())
plt.close(fig);print('Rendered docs/architecture.png and architecture.pdf')
