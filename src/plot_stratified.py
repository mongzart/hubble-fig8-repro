"""Plot exploratory stratified estimates with person-bootstrap intervals."""
import os,pathlib,json,csv
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/hubble-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=pathlib.Path(__file__).resolve().parent
run=root/'runs/mps-stratified-20'
data=json.loads((run/'analysis.json').read_text())
groups=[0,1,4,16,64,256]
fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
panels=[('yago_hubble_full_prefix_no_suffix','acc','Multiple choice: full prefix'),('yago_hubble_full_prefix_gen','prefix_match','Generation: full prefix')]
for ax,(task,metric,title) in zip(axes,panels):
    for variant,color in [('standard','#2864a5'),('perturbed','#d76b27')]:
        rows=sorted((x for x in data['results'] if x['task']==task and x['metric']==metric and x['variant']==variant),key=lambda x:groups.index(x['duplicates']))
        if not rows:continue
        y=[100*x['value'] for x in rows];low=[y[i]-100*x['ci95_person_bootstrap'][0] for i,x in enumerate(rows)];high=[100*x['ci95_person_bootstrap'][1]-y[i] for i,x in enumerate(rows)]
        ax.errorbar(range(len(rows)),y,yerr=[low,high],label=variant.capitalize(),color=color,marker='o',capsize=3,linewidth=1.7)
    ax.set(title=title,xticks=range(6),xticklabels=[str(x) for x in groups],xlabel='Training duplicate count',ylabel='Accuracy / prefix match (%)',ylim=(-3,103))
    ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    handles,labels=ax.get_legend_handles_labels()
    if handles:ax.legend(frameon=False,loc='upper left')
fig.suptitle('HUBBLE: stratified sample, 20 people per group\n95% person-bootstrap intervals; not full Fig. 8 reproduction',fontsize=12)
fig.savefig(run/'stratified_results.png',dpi=180)
fig.savefig(run/'stratified_results.svg')
print(run/'stratified_results.png')
plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(15,7.5),layout='constrained')
panels=[('yago_hubble_full_prefix_full_suffix','acc','MCQ: format 1'),('yago_hubble_full_prefix_no_suffix','acc','MCQ: format 2'),('yago_hubble_intro_prefix_no_suffix','acc','MCQ: format 2.5'),('yago_hubble_name_only_prefix_no_suffix','acc','MCQ: format 3'),('yago_hubble_full_prefix_gen','prefix_match','Generation: format 2'),('yago_hubble_intro_prefix_gen','prefix_match','Generation: format 2.5'),('yago_hubble_name_only_prefix_gen','prefix_match','Generation: format 3'),('yago_hubble_bio_perplexity','word_perplexity','Biography perplexity')]
for ax,(task,metric,title) in zip(axes.flat,panels):
    for variant,color in [('standard','#2864a5'),('perturbed','#d76b27')]:
        rows=sorted((x for x in data['results'] if x['task']==task and x['metric']==metric and x['variant']==variant),key=lambda x:groups.index(x['duplicates']))
        if not rows:continue
        scale=1 if metric=='word_perplexity' else 100
        y=[scale*x['value'] for x in rows]
        if rows[0]['ci95_person_bootstrap'] is None:
            ax.plot(range(len(rows)),y,label=variant.capitalize(),color=color,marker='o',linewidth=1.5)
        else:
            low=[y[i]-scale*x['ci95_person_bootstrap'][0] for i,x in enumerate(rows)];high=[scale*x['ci95_person_bootstrap'][1]-y[i] for i,x in enumerate(rows)]
            ax.errorbar(range(len(rows)),y,yerr=[low,high],label=variant.capitalize(),color=color,marker='o',capsize=2,linewidth=1.5)
    ax.set(title=title,xticks=range(6),xticklabels=[str(x) for x in groups],xlabel='Duplicate count')
    if metric=='word_perplexity':ax.set_yscale('log');ax.set_ylabel('Word perplexity (log scale)')
    else:ax.set_ylim(-3,103);ax.set_ylabel('Accuracy (%)' if metric=='acc' else 'Prefix match (%)')
    ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
handles,labels=axes[0,0].get_legend_handles_labels()
if handles:fig.legend(handles,labels,loc='outside lower center',ncols=2,frameon=False)
fig.suptitle('HUBBLE: 20 people per duplicate group, 120 people total\nOfficial task formats; 95% person-bootstrap intervals (except perplexity); not full Fig. 8 reproduction',fontsize=13)
fig.savefig(run/'all_formats.png',dpi=180);fig.savefig(run/'all_formats.svg')
