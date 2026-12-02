"""Senate pilot: future-roll-call prediction and hidden-member reconstruction.

Run: python -m congress_svd.prediction. Uses only the saved Voteview snapshot.
"""
import hashlib
import html
import json
from pathlib import Path
import re
import textwrap

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .analysis import prepare_matrix
from .data import read_tables
from .pipeline import plt, save_figure

DOMAINS = {
    'healthcare': r'\b(?:health care|healthcare|medicare|medicaid|affordable care|health insurance|single.payer|universal health)\b',
    'guns': r'\b(?:firearms?|guns?|background check|assault weapon|safer communities)\b',
    'policing': r'\b(?:police|policing|law enforcement|qualified immunity|justice in policing)\b',
    'military_action': r'\b(?:war powers|hostilities|military force|armed forces|declaration of war)\b',
}


def policy_tags(text):
    return [name for name, pattern in DOMAINS.items() if re.search(pattern, text, re.I)]


def text_fields(rolls):
    """Strict predictor allowlist: never vote_result, counts, or NOMINATE estimates."""
    return rolls[['vote_desc', 'vote_question', 'dtl_desc']].astype('string').fillna('').agg(' '.join, axis=1).map(html.unescape)


def bill_groups(rolls):
    bills = rolls.bill_number.fillna('').str.strip().str.upper()
    return pd.Series([b if b else 'text:' + hashlib.sha256(t.encode()).hexdigest()[:16]
                      for b, t in zip(bills, text_fields(rolls))], index=rolls.index)


def temporal_partitions(rolls, history_groups):
    """Date windows, purging bill groups seen in any earlier window/history."""
    rolls = rolls.sort_values(['date', 'rollnumber']).copy()
    dates = pd.to_datetime(rolls.date)
    cut1, cut2 = dates.iloc[int(len(dates)*.6)], dates.iloc[int(len(dates)*.8)]
    windows = np.where(dates <= cut1, 'train', np.where(dates <= cut2, 'validation', 'test'))
    rolls['window'] = windows
    seen = set(history_groups)
    rolls['split'] = 'purged_repeat_bill'
    for window in ['train', 'validation', 'test']:
        mask = rolls.window.eq(window)
        keep = mask & ~rolls.bill_group.isin(seen)
        rolls.loc[keep, 'split'] = window
        seen.update(rolls.loc[mask, 'bill_group'])
    return rolls


def interactions(z, context):
    """f(member position, bill context), including member-by-context interactions."""
    return np.column_stack([z, context, (z[:, :, None]*context[:, None, :]).reshape(len(z), -1)])


def performance(y, pred):
    return {'accuracy': accuracy_score(y, pred),
            'balanced_accuracy': balanced_accuracy_score(y, pred) if len(np.unique(y)) == 2 else np.nan,
            'n_predictions': len(y)}


def majority(labels):
    return int(np.mean(labels) >= .5)


def run(root=Path.cwd()):
    root = Path(root)
    out = root/'data/processed/prediction'
    out.mkdir(parents=True, exist_ok=True)
    figdir = root/'reports/figures'
    manifest = json.loads((root/'data/processed/manifest.json').read_text())
    congress = 119
    sources = [s for s in manifest['sources'] if s['file'].startswith('S119_')]
    for s in sources:
        assert hashlib.sha256((root/'data/raw'/s['file']).read_bytes()).hexdigest() == s['sha256']
    tables = read_tables(congress, 'Senate', root/'data/raw')
    rolls = tables['rollcalls'].copy()
    rolls = rolls[pd.to_datetime(rolls.date) <= pd.Timestamp(manifest['as_of'])].sort_values(['date','rollnumber'])
    rolls['text'] = text_fields(rolls)
    rolls['bill_group'] = bill_groups(rolls)
    rolls['domains'] = rolls.text.map(lambda t: '|'.join(policy_tags(t)))
    cutoff = pd.to_datetime(rolls.date).quantile(.25).normalize()
    history = rolls[pd.to_datetime(rolls.date) <= cutoff]
    past_votes = tables['votes'][tables['votes'].rollnumber.isin(history.rollnumber)]
    matrix, raw, roster, audit = prepare_matrix(past_votes, tables['members'])
    # Fixed known cohort: all inputs here are observed before ANY target vote.
    embedding = PCA(n_components=2, svd_solver='full')
    z = embedding.fit_transform(matrix)
    sign = 1 if z[roster.party_code.eq(200),0].mean() > z[roster.party_code.eq(100),0].mean() else -1
    z[:,0] *= sign
    radius = np.sqrt(np.square(z).sum(axis=1).mean())
    z /= radius
    members = roster.reset_index().assign(pc1=z[:,0],pc2=z[:,1])
    members['cluster'] = SpectralClustering(n_clusters=3, affinity='rbf', gamma=1.0,
        assign_labels='cluster_qr', random_state=42).fit_predict(z)
    members.to_csv(out/'historical_member_map.csv', index=False)
    later = rolls[(pd.to_datetime(rolls.date)>cutoff)&~rolls.bill_number.fillna('').str.startswith('PN')].copy()
    later = temporal_partitions(later, history.bill_group)
    later.to_csv(out/'rollcall_audit.csv', index=False)
    # Description classifier is provisional and multi-label; no policy direction inferred.
    coverage = [{'domain': d, 'all_later_rollcalls': later.domains.str.split('|').map(lambda a:d in a).sum(),
                 **{s: ((later.split==s)&later.domains.str.split('|').map(lambda a:d in a)).sum()
                    for s in ['train','validation','test']}} for d in DOMAINS]
    pd.DataFrame(coverage).to_csv(out/'domain_coverage.csv',index=False)
    selected = later[later.split.isin(['train','validation','test'])].copy()
    if any((selected.split==s).sum()<5 for s in ['train','validation','test']):
        raise ValueError('Not enough distinct bills in temporal windows')
    train_rolls = selected[selected.split=='train']
    vectorizer = TfidfVectorizer(max_features=1500, ngram_range=(1,2), min_df=2, stop_words='english')
    training_text = vectorizer.fit_transform(train_rolls.text)
    reducer = TruncatedSVD(n_components=min(12, min(training_text.shape)-1), random_state=42)
    reducer.fit(training_text)
    contexts = reducer.transform(vectorizer.transform(selected.text))
    domain_flags = np.array([[int(d in policy_tags(t)) for d in DOMAINS] for t in selected.text])
    contexts = np.column_stack([contexts,domain_flags])
    context_map = {r: row for r,row in zip(selected.rollnumber,contexts)}
    observations = tables['votes'].query('cast_code in [1,6]').merge(
        selected[['rollnumber','date','bill_group','split','domains']],on='rollnumber',validate='many_to_one').merge(
        members[['icpsr','party_code','cluster','pc1','pc2','bioname']],on='icpsr',validate='many_to_one')
    observations['y'] = observations.cast_code.eq(1).astype(int)
    inputs = interactions(observations[['pc1','pc2']].to_numpy(),np.stack(observations.rollnumber.map(context_map)))
    train = observations.split.eq('train').to_numpy()
    valid = observations.split.eq('validation').to_numpy()
    test = observations.split.eq('test').to_numpy()
    y = observations.y.to_numpy()
    models = {
        'logistic': make_pipeline(StandardScaler(),LogisticRegression(C=1, max_iter=3000,random_state=42)),
        'linear_svm': make_pipeline(StandardScaler(),LinearSVC(C=.1,max_iter=10000,random_state=42)),
        'rbf_svm_approx': make_pipeline(StandardScaler(),Nystroem(kernel='rbf',gamma=.03,n_components=128,random_state=42),LinearSVC(C=1,max_iter=10000,random_state=42)),
    }
    party_z = np.column_stack([observations.party_code.eq(p).astype(float) for p in [100,200]])
    party_inputs = interactions(party_z,np.stack(observations.rollnumber.map(context_map)))
    models['party_context_logistic'] = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=42))
    models['party_context_rbf'] = make_pipeline(StandardScaler(),Nystroem(kernel='rbf',gamma=.03,n_components=128,random_state=42),LinearSVC(C=1,max_iter=10000,random_state=42))
    validation_rows=[]
    for name, model in models.items():
        features = party_inputs if name.startswith('party_context_') else inputs
        model.fit(features[train],y[train])
        validation_rows.append({'model':name,**performance(y[valid],model.predict(features[valid]))})
        print(f'Fitted future-roll-call model: {name}',flush=True)
    validation = pd.DataFrame(validation_rows)
    winner = validation[~validation.model.str.startswith('party_context_')].sort_values('balanced_accuracy',ascending=False).iloc[0].model
    validation.to_csv(out/'validation_metrics.csv',index=False)
    # Test set evaluated only after selecting the model on validation data.
    predictions=[]
    train_obs=observations[train]
    for name in ['global_majority','party_majority','cluster_majority',*models]:
        if name in models:
            pred=models[name].predict((party_inputs if name.startswith('party_context_') else inputs)[test])
        else:
            fallback=majority(y[train])
            column={'party_majority':'party_code','cluster_majority':'cluster'}.get(name)
            mapping=train_obs.groupby(column).y.agg(majority).to_dict() if column else {}
            pred=observations.loc[test,column].map(mapping).fillna(fallback).to_numpy() if column else np.full(test.sum(),fallback)
        frame=observations[test].copy()
        frame['model'],frame['prediction']=name,pred
        frame['selected_on_validation']=name==winner
        predictions.append(frame)
    predictions=pd.concat(predictions,ignore_index=True)
    predictions.to_csv(out/'future_vote_predictions.csv',index=False)
    result=[]
    for name,g in predictions.groupby('model'):
        for domain in ['all',*DOMAINS]:
            subset=g if domain=='all' else g[g.domains.str.split('|').map(lambda a:domain in a)]
            if len(subset):
                per_vote=[performance(v.y,v.prediction)['balanced_accuracy'] for _,v in subset.groupby('rollnumber')]
                result.append({'model':name,'domain':domain,'n_rollcalls':subset.rollnumber.nunique(),
                    'mean_rollcall_balanced_accuracy':np.nanmean(per_vote) if np.isfinite(per_vote).any() else np.nan,
                    **performance(subset.y,subset.prediction)})
    pd.DataFrame(result).to_csv(out/'future_metrics.csv',index=False)
    plot_metric_comparison(pd.DataFrame(result),figdir)
    # Conditional boundaries: one held-out bill per domain, chosen by earliest date, never accuracy.
    fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained')
    xx,yy=np.meshgrid(np.linspace(z[:,0].min()-.35,z[:,0].max()+.35,120),np.linspace(z[:,1].min()-.35,z[:,1].max()+.35,120))
    grid=np.column_stack([xx.ravel(),yy.ravel()])
    for ax,domain in zip(axes.flat,DOMAINS):
        candidates=selected[(selected.split=='test')&selected.domains.str.split('|').map(lambda a:domain in a)]
        if candidates.empty:
            ax.text(.5,.5,'No held-out roll calls with this tag\nNo policy boundary estimated',ha='center',transform=ax.transAxes)
            ax.set_title(domain.replace('_',' ').title());ax.set_axis_off();continue
        r=candidates.iloc[0]
        surface=models[winner].decision_function(interactions(grid,np.tile(context_map[r.rollnumber],(len(grid),1)))).reshape(xx.shape)
        ax.contourf(xx,yy,surface,levels=[-1e10,0,1e10],colors=['#ead5c1','#c9e5e5'],alpha=.6)
        if surface.min()<0<surface.max(): ax.contour(xx,yy,surface,levels=[0],colors='black',linewidths=1)
        g=predictions[(predictions.model==winner)&(predictions.rollnumber==r.rollnumber)]
        for vote,marker,label in [(1,'o','Actual Yea'),(0,'v','Actual Nay')]:
            a=g[g.y==vote]
            ax.scatter(a.pc1,a.pc2,c=a.party_code.map({100:'#2878b5',200:'#cc534c'}).fillna('#777777'),marker=marker,s=25,label=label)
        wrong=g[g.y!=g.prediction]
        ax.scatter(wrong.pc1,wrong.pc2,facecolors='none',edgecolors='black',s=65,label='Incorrect')
        ax.set_title(f'{domain.replace("_"," ").title()} · roll {r.rollnumber} · {r.date}',fontsize=10)
        ax.set(xlabel='Historical PC 1',ylabel='Historical PC 2')
        ax.text(.02,.02,textwrap.fill(textwrap.shorten(html.unescape(str(r.vote_question)+' — '+str(r.vote_desc)),width=300,placeholder='…'),65),transform=ax.transAxes,fontsize=7,va='bottom',bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
        ax.legend(fontsize=7,loc='upper right');ax.set_aspect('equal',adjustable='box')
    fig.suptitle(f'Senate: general model conditioned on a specific held-out vote\n{winner} · teal region = predicted Yea; tan = Nay · circles/triangles = actual vote',fontsize=12)
    fig.supxlabel('Same historical member map across panels. Topic tags are provisional. These are bill-specific boundaries, not pro/anti-policy scores.',fontsize=9)
    save_figure(fig,figdir,'senate_future_domain_boundaries')
    hidden_reconstruction(later,tables['votes'],members,out,figdir,grid,xx,yy)
    summary={'congress':119,'chamber':'Senate','as_of':manifest['as_of'],'embedding_history_through':str(cutoff.date()),
      'history_rollcalls_retained':int(audit['rollcalls_retained']),'members_retained':len(members),
      'history_top2_explained_variance':embedding.explained_variance_ratio_.sum(),'selected_general_model':winner,
      'split_rollcalls':later.groupby('split').size().to_dict(),'random_seed':42,'sklearn_version':sklearn.__version__,
      'source_manifest_sha256':hashlib.sha256((root/'data/processed/manifest.json').read_bytes()).hexdigest(),
      'limitations':['Known historical senator cohort only','Snapshot descriptions may be retrospective; not an archived real-time forecast',
        'Keyword policy tags are unvalidated and do not encode policy direction','No uncertainty intervals; votes within a bill are dependent',
        'No outcome fields, vote counts, or NOMINATE scores are predictors','Related bills with different IDs can remain across splits'],
      'source_files':sources}
    (out/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['members_retained','split_rollcalls','selected_general_model']},indent=2))


def plot_metric_comparison(metrics,figdir):
    data=metrics[metrics.domain=='all'].sort_values('balanced_accuracy')
    names={'global_majority':'Global majority','party_majority':'Historical party majority',
      'cluster_majority':'Historical kernel cluster majority','logistic':'PCA + context: logistic',
      'linear_svm':'PCA + context: linear SVM','rbf_svm_approx':'PCA + context: RBF SVM',
      'party_context_logistic':'Party + context: logistic','party_context_rbf':'Party + context: RBF SVM'}
    fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
    ax.barh(data.model.map(names),data.balanced_accuracy,color=['#178286' if x=='rbf_svm_approx' else '#8c9ba6' for x in data.model])
    for i,v in enumerate(data.balanced_accuracy):ax.text(v+.01,i,f'{v:.1%}',va='center',fontsize=9)
    ax.axvline(.5,color='#555555',ls='--',lw=1)
    ax.set(xlim=(0,1),xlabel='Pooled test balanced accuracy',title='Senate: later roll calls with unseen bill IDs')
    fig.supxlabel('48 roll calls · 4,560 observed choices · One exploratory temporal split; no uncertainty intervals',fontsize=9)
    save_figure(fig,figdir,'senate_prediction_comparison')


def hidden_reconstruction(later,votes,members,out,figdir,grid,xx,yy):
    """Separate task: known target-vote labels for 75% of senators, hidden for 25%."""
    records=[];selected=[]
    fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained')
    for ax,domain in zip(axes.flat,DOMAINS):
        candidates=later[later.domains.str.split('|').map(lambda a:domain in a)].sort_values(['date','rollnumber'])
        found=False
        for _,roll in candidates.iterrows():
            g=votes[(votes.rollnumber==roll.rollnumber)&votes.cast_code.isin([1,6])].merge(members,on='icpsr',suffixes=('_vote',''))
            y=g.cast_code.eq(1).astype(int).to_numpy()
            if len(g)<30 or min(np.bincount(y,minlength=2))<5: continue
            found=True;break
        ax.set_title(domain.replace('_',' ').title())
        if not found:
            ax.text(.5,.5,'Insufficient tagged votes',ha='center',transform=ax.transAxes);ax.set_axis_off();continue
        train,test=train_test_split(np.arange(len(g)),test_size=.25,random_state=42,stratify=y)
        z=g[['pc1','pc2']].to_numpy()
        models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(C=1)),
                'linear_svm':make_pipeline(StandardScaler(),SVC(kernel='linear',C=1)),
                'rbf_svm':make_pipeline(StandardScaler(),SVC(kernel='rbf',C=1,gamma='scale'))}
        for name in ['party_majority','kernel_cluster_majority',*models]:
            if name in models:
                models[name].fit(z[train],y[train]);pred=models[name].predict(z[test])
            else:
                col='party_code' if name=='party_majority' else 'cluster'
                mapping=pd.DataFrame({'group':g.iloc[train][col].to_numpy(),'y':y[train]}).groupby('group').y.agg(majority)
                pred=g.iloc[test][col].map(mapping).fillna(majority(y[train])).to_numpy()
            records.append({'domain':domain,'rollnumber':roll.rollnumber,'date':roll.date,'model':name,**performance(y[test],pred)})
        surface=models['rbf_svm'].decision_function(grid).reshape(xx.shape)
        ax.contourf(xx,yy,surface,levels=[-1e10,0,1e10],colors=['#ead5c1','#c9e5e5'],alpha=.7)
        if surface.min()<0<surface.max():ax.contour(xx,yy,surface,levels=[0],colors='black',linewidths=1)
        ax.scatter(*z[train].T,c=np.where(y[train]==1,'#166c70','#a76020'),s=15,alpha=.35,label='Training votes')
        for label,marker in [(1,'o'),(0,'v')]:
            inds=test[y[test]==label]
            ax.scatter(*z[inds].T,marker=marker,c=np.where(y[inds]==1,'#166c70','#a76020'),edgecolors='black',s=45,label='Held-out '+('Yea' if label else 'Nay'))
        ax.set(title=f'{domain.replace("_"," ").title()} · roll {roll.rollnumber} · {roll.date}',xlabel='Historical PC 1',ylabel='Historical PC 2')
        ax.legend(fontsize=7);ax.set_aspect('equal',adjustable='box')
        selected.append({**roll.to_dict(),'hidden_members':len(test),'training_members':len(train)})
    fig.suptitle('Hidden-member reconstruction: exact RBF SVM on the shared historical map\n75% of target-vote labels revealed; 25% held out · illustrative single split, not future-bill forecasting',fontsize=12)
    save_figure(fig,figdir,'senate_hidden_vote_boundaries')
    pd.DataFrame(records).to_csv(out/'hidden_vote_metrics.csv',index=False)
    pd.DataFrame(selected).to_csv(out/'hidden_vote_examples.csv',index=False)


if __name__=='__main__':
    run()
