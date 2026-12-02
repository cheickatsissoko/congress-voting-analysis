"""Context-aware evidence tracker for the official current Senate roster.

Run python -m congress_svd.issue_tracker [--refresh] [--as-of YYYY-MM-DD].
Raw tracker inputs stay in their own dated cache. Predictive models are unchanged.
"""
import argparse
from datetime import date, datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
from urllib.request import Request,urlopen
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from .data import download,read_tables
from .pipeline import plt,save_figure


def motion_type(question,bill,text):
    q=str(question).lower()
    if str(bill).upper().startswith('PN') or 'nomination' in q:return 'nomination'
    if re.search(r'cloture|motion to proceed|motion to table|point of order|appeal',q):return 'procedural'
    if re.search(r'reserve fund|sense of the senate|sense of congress',text,re.I):return 'nonbinding_signal'
    if re.search(r'passage|joint resolution|conference report|overriding',q):return 'legislation'
    if 'amendment' in q:return 'amendment'
    return 'needs_context'


def current_roster(path):
    tree=ET.parse(path)
    records=[]
    for member in tree.getroot().findall('member'):
        fields={x.tag:(x.text or '').strip() for x in member}
        records.append({'bioguide_id':fields['bioguide_id'],'name':fields['first_name']+' '+fields['last_name'],
            'state':fields['state'],'current_party':fields['party'],'senate_class':fields['class'],'website':fields['website']})
    roster=pd.DataFrame(records)
    if roster.bioguide_id.duplicated().any() or roster.empty:raise ValueError('Invalid current roster')
    return roster.sort_values(['state','name']).reset_index(drop=True)


def vote_label(code):
    if pd.isna(code):return 'No covered Senate record'
    return {0:'Not a member at vote',1:'Yea',2:'Paired Yea',3:'Announced Yea',4:'Announced Nay',5:'Paired Nay',6:'Nay',7:'Present',8:'Present',9:'Not voting'}.get(int(code),'Unknown code')


def peer_departure(choices):
    """Compare actual Yea/Nay to same-party peers, excluding self; ties undefined."""
    x=choices.copy()
    x['observed']=x.cast_code.isin([1,6]);x['yea']=x.cast_code.eq(1).astype(int)
    groups=x.groupby(['motion_id','party_code'])
    peer_n=groups['observed'].transform('sum')-x.observed.astype(int)
    peer_yes=groups['yea'].transform('sum')-x.yea
    majority=(peer_yes>peer_n/2).astype(int)
    eligible=x.observed&(peer_n>=5)&(peer_yes!=peer_n/2)
    x['peer_comparable']=eligible
    x['party_departure']=np.where(eligible,x.yea!=majority,np.nan)
    return x


def annotate(rolls,taxonomy,reviewed):
    review={(a['congress'],a['rollnumber']):a for a in reviewed}
    records=[]
    for r in rolls.itertuples(index=False):
        text=html.unescape(' '.join(str(getattr(r,k)) if pd.notna(getattr(r,k)) else '' for k in ['vote_desc','vote_question','dtl_desc']))
        a=review.get((r.congress,r.rollnumber))
        matches=[i['issue_id'] for i in taxonomy if re.search(i['pattern'],text,re.I)]
        if a:matches=sorted(set(matches)|set(a['issue_ids']))
        if not matches:continue
        kind=motion_type(r.vote_question,r.bill_number,text)
        if a:kind='reviewed_decision'
        records.append({'motion_id':f'{r.congress}:{r.rollnumber}','congress':r.congress,'rollnumber':r.rollnumber,
          'date':r.date,'bill_number':r.bill_number if pd.notna(r.bill_number) else '',
          'question':r.vote_question if pd.notna(r.vote_question) else '',
          'description':html.unescape(str(r.vote_desc)) if pd.notna(r.vote_desc) else '',
          'issue_ids':'|'.join(matches),'motion_type':kind,
          'eligible_candidate':kind in ['legislation','amendment','reviewed_decision'],
          'evidence_level':'reviewed_motion' if a else 'context_screen_candidate',
          'reviewed_title':a['title'] if a else '', 'yea_meaning':a['yea_meaning'] if a else '',
          'direction_reviewed_issues':'|'.join(a['issue_ids']) if a else '',
          'source_url':f'https://www.senate.gov/legislative/LIS/roll_call_votes/vote{r.congress}{r.session}/vote_{r.congress}_{r.session}_{r.clerk_rollnumber:05d}.htm',
          'bill_group':f'{r.congress}:{r.bill_number}' if pd.notna(r.bill_number) else f'{r.congress}:motion:{r.rollnumber}'})
    return pd.DataFrame(records)


def refresh_cache(cache):
    records=download([119],['Senate'],cache,refresh=True)
    url='https://www.senate.gov/general/contact_information/senators_cfm.xml'
    with urlopen(Request(url,headers={'User-Agent':'congress-voting-analysis research'}),timeout=60) as response:payload=response.read()
    (cache/'current_senators.xml').write_bytes(payload)
    records.append({'file':'current_senators.xml','url':url,'sha256':hashlib.sha256(payload).hexdigest(),
      'bytes':len(payload),'retrieved_at_utc':datetime.now(timezone.utc).isoformat()})
    (cache/'sources.json').write_text(json.dumps(records,indent=2)+'\n')


def run(root,as_of,refresh=False):
    if not '2025-01-03' <= as_of < '2027-01-03':
        raise ValueError('This tracker supports the 119th Congress; a new Congress needs a new source configuration')
    root=Path(root);cache=root/f'.cache/senate-tracker-{as_of}'
    cache.mkdir(parents=True,exist_ok=True)
    if refresh:refresh_cache(cache)
    fresh=json.loads((cache/'sources.json').read_text())
    for s in fresh:
        if hashlib.sha256((cache/s['file']).read_bytes()).hexdigest()!=s['sha256']:raise ValueError('Tracker source checksum mismatch')
    original=json.loads((root/'data/processed/manifest.json').read_text())
    history_sources=[s for s in original['sources'] if re.match(r'S11[1-8]_',s['file'])]
    for s in history_sources:
        if hashlib.sha256((root/'data/raw'/s['file']).read_bytes()).hexdigest()!=s['sha256']:raise ValueError('Historical source checksum mismatch')
    roster=current_roster(cache/'current_senators.xml')
    taxonomy=json.loads((root/'data/annotations/issue_taxonomy.json').read_text())
    reviewed=json.loads((root/'data/annotations/reviewed_motions.json').read_text())
    out=root/'data/processed/tracker';out.mkdir(parents=True,exist_ok=True)
    roll_frames=[];choice_frames=[];membership_frames=[]
    for congress in range(111,120):
        tables=read_tables(congress,'Senate',cache if congress==119 else root/'data/raw')
        rolls=tables['rollcalls'];rolls=rolls[pd.to_datetime(rolls.date)<=pd.Timestamp(as_of)]
        roll_frames.append(rolls)
        members=tables['members'][['icpsr','bioguide_id','party_code']]
        membership_frames.append(members.assign(congress=congress))
        votes=tables['votes'][tables['votes'].rollnumber.isin(rolls.rollnumber)].merge(members,on='icpsr',validate='many_to_one')
        votes['motion_id']=str(congress)+':'+votes.rollnumber.astype(str)
        choice_frames.append(votes[['motion_id','bioguide_id','party_code','cast_code']])
    all_rolls=pd.concat(roll_frames,ignore_index=True)
    motions=annotate(all_rolls,taxonomy,reviewed)
    assert motions.motion_id.is_unique
    # Compute historical party baselines from ALL senators, before selecting today's cohort.
    all_choices=pd.concat(choice_frames,ignore_index=True)
    choices=peer_departure(all_choices[all_choices.motion_id.isin(motions.motion_id)])
    choices=choices[choices.bioguide_id.isin(roster.bioguide_id)].copy()
    choices['vote']=choices.cast_code.map(vote_label)
    all_members=pd.concat(membership_frames)
    roster['covered_in_current_voteview']=roster.bioguide_id.isin(all_members.loc[all_members.congress==119,'bioguide_id'])
    roster['has_covered_senate_history']=roster.bioguide_id.isin(all_members.bioguide_id)
    latest=pd.to_datetime(all_rolls.loc[all_rolls.congress==119,'date']).max().date()
    roster.to_csv(out/'current_senators.csv',index=False)
    motions.to_csv(out/'motion_context_audit.csv',index=False)
    choices.drop(columns=['observed','yea']).to_csv(out/'member_choices.csv.gz',index=False,compression='gzip')
    # Long summaries retain zero evidence and denominators for every current member/issue.
    joined=choices.merge(motions,on='motion_id',validate='many_to_one')
    summary=[]
    coverage=[]
    for issue in taxonomy:
        match=motions.issue_ids.str.split('|').map(lambda v:issue['issue_id'] in v)
        for period in ['history_2009_onward','current_congress','lame_duck_2026']:
            period_mask=pd.Series(True,index=motions.index)
            if period=='current_congress':period_mask=motions.congress.eq(119)
            if period=='lame_duck_2026':period_mask=(motions.congress.eq(119)&motions.date.gt('2026-11-03'))
            subset=motions[match&period_mask]
            eligible=subset[subset.eligible_candidate]
            coverage.append({'issue_id':issue['issue_id'],'issue':issue['label'],'period':period,'screened_motions':len(subset),
                'eligible_candidates':len(eligible),'distinct_bill_groups':eligible.bill_group.nunique(),
                'reviewed_motions':int(subset.direction_reviewed_issues.str.split('|').map(lambda v:issue['issue_id'] in v).sum()),
                'procedural':int(subset.motion_type.eq('procedural').sum()),'nominations_excluded':int(subset.motion_type.eq('nomination').sum())})
            evidence=joined[joined.motion_id.isin(eligible.motion_id)]
            grouped={bio:g for bio,g in evidence.groupby('bioguide_id')}
            for senator in roster.itertuples(index=False):
                g=grouped.get(senator.bioguide_id,pd.DataFrame(columns=evidence.columns))
                observed=g[g.cast_code.isin([1,6])]
                comp=observed[observed.peer_comparable.astype(bool)]
                summary.append({'bioguide_id':senator.bioguide_id,'name':senator.name,'state':senator.state,
                  'current_party':senator.current_party,'issue_id':issue['issue_id'],'issue':issue['label'],'period':period,
                  'observed_choices':len(observed),'distinct_bill_groups':observed.bill_group.nunique(),
                  'yea':int(g.cast_code.eq(1).sum()),'nay':int(g.cast_code.eq(6).sum()),
                  'not_voting':int(g.cast_code.eq(9).sum()),'present':int(g.cast_code.isin([7,8]).sum()),
                  'peer_comparable_choices':len(comp),'party_departures':int(comp.party_departure.sum()) if len(comp) else 0,
                  'party_departure_rate':float(comp.party_departure.mean()) if len(comp)>=10 else np.nan,
                  'latest_observed_date':observed.date.max() if len(observed) else '',
                  'evidence_status':'observed_record' if len(observed) else 'no_observed_evidence_in_covered_data'})
    summary=pd.DataFrame(summary);coverage=pd.DataFrame(coverage)
    summary.to_csv(out/'senator_issue_summary.csv',index=False);coverage.to_csv(out/'issue_coverage.csv',index=False)
    anchor_rows=[]
    for a in reviewed:
        motion_id=f"{a['congress']}:{a['rollnumber']}"
        rows=roster[['bioguide_id','name','state','current_party']].merge(choices[choices.motion_id==motion_id][['bioguide_id','cast_code']],on='bioguide_id',how='left',validate='one_to_one')
        rows['motion_id']=motion_id;rows['date']=motions.set_index('motion_id').loc[motion_id,'date'];rows['title']=a['title'];rows['vote']=rows.cast_code.map(vote_label)
        rows['yea_meaning']=a['yea_meaning'];rows['source_url']=a['source_url'];rows['issue_ids']='|'.join(a['issue_ids'])
        anchor_rows.append(rows)
    anchors=pd.concat(anchor_rows,ignore_index=True);anchors.to_csv(out/'reviewed_senator_votes.csv',index=False)
    model_manifest=json.loads((root/'data/processed/prediction/manifest.json').read_text())
    model_roster=pd.read_csv(root/'data/processed/prediction/historical_member_map.csv')
    original_votes=read_tables(119,'Senate',root/'data/raw')['votes']
    original_splits=pd.read_csv(root/'data/processed/prediction/rollcall_audit.csv')[['rollnumber','split']]
    observed_targets=original_votes[original_votes.cast_code.isin([1,6])&original_votes.icpsr.isin(model_roster.icpsr)].merge(original_splits,on='rollnumber',validate='many_to_one')
    counts=[{'stage':'Historical PCA','rollcalls':model_manifest['history_rollcalls_retained'],'observed_member_votes':None,'members':len(model_roster)}]
    for stage in ['train','validation','test']:
        g=observed_targets[observed_targets.split==stage]
        counts.append({'stage':stage,'rollcalls':g.rollnumber.nunique(),'observed_member_votes':len(g),'members':g.icpsr.nunique()})
    training=pd.DataFrame(counts)
    training.to_csv(out/'prediction_sample_sizes.csv',index=False)
    splits=pd.read_csv(root/'data/processed/prediction/rollcall_audit.csv')[['rollnumber','split']]
    readiness=[]
    current_motions=motions[motions.congress==119].merge(splits,on='rollnumber',how='left')
    for issue in taxonomy:
        matched=current_motions[current_motions.issue_ids.str.split('|').map(lambda ids:issue['issue_id'] in ids)]
        eligible=matched[matched.eligible_candidate]
        counts={stage:int(eligible.split.eq(stage).sum()) for stage in ['train','validation','test']}
        readiness.append({'issue_id':issue['issue_id'],**counts,'assessment':'insufficient for a standalone issue model' if min(counts.values())<5 else 'candidate for further review; counts alone do not validate a model'})
    pd.DataFrame(readiness).to_csv(out/'issue_prediction_readiness.csv',index=False)
    manifest={'as_of':as_of,'roster_source':'https://www.senate.gov/general/contact_information/senators_cfm.xml',
      'current_senators':len(roster),'latest_voteview_date':str(latest),'history_start':'2009-01-01',
      'unmatched_current_senators':roster.loc[~roster.covered_in_current_voteview,['name','bioguide_id']].to_dict('records'),
      'issues':len(taxonomy),'reviewed_examples':len(reviewed),'screened_motions':len(motions),
      'current_congress_rollcalls':int(all_rolls.congress.eq(119).sum()),
      'lame_duck_rollcalls':int(((all_rolls.congress==119)&all_rolls.date.gt('2026-11-03')).sum()),
      'sources':fresh+history_sources,'annotation_hashes':{n:hashlib.sha256((root/'data/annotations'/n).read_bytes()).hexdigest() for n in ['issue_taxonomy.json','reviewed_motions.json']},
      'limits':['Keyword candidates are not fully reviewed issue positions','No evidence is not opposition',
                'Voteview freshness differs from current roster freshness','No newly trained 14-issue prediction model',
                'Only five selected historical motions have reviewed direction; not an exhaustive scorecard',
                'Historical comparisons follow today\'s survivors, not the full historical Senate']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    plot_coverage(coverage,root/'reports/figures',str(latest))
    render_report(root,roster,motions,choices,summary,coverage,anchors,taxonomy,manifest)
    print(json.dumps({k:manifest[k] for k in ['latest_voteview_date','issues','current_senators','unmatched_current_senators','screened_motions','lame_duck_rollcalls']},indent=2))


def plot_coverage(coverage,directory,latest):
    data=coverage[coverage.period=='current_congress'].sort_values('eligible_candidates')
    fig,ax=plt.subplots(figsize=(11,7),layout='constrained')
    ax.barh(data.issue,data.eligible_candidates,color='#217f85',label='Substantive candidates (not all reviewed)')
    for i,n in enumerate(data.eligible_candidates):ax.text(n+.4,i,str(n),va='center',fontsize=9)
    ax.set(xlabel='Substantive candidate roll calls (not all reviewed)',
           xlim=(0,float(data.eligible_candidates.max())+1.3),
           title='Current Senate issue coverage: evidence before prediction')
    fig.supxlabel(f'119th Congress · Voteview through {latest} · Keywords can miss relevant motions · Zero is not opposition',fontsize=9)
    save_figure(fig,directory,'senate_issue_coverage')


def render_report(root,roster,motions,choices,summary,coverage,anchors,taxonomy,manifest):
    # Compact relational payload: text appears once per motion, not once per senator.
    payload={'roster':roster.to_dict('records'),'motions':motions.to_dict('records'),
      'choices':choices[['bioguide_id','motion_id','cast_code','party_departure']].replace({np.nan:None}).values.tolist(),
      'summary':summary.replace({np.nan:None}).to_dict('records'),'coverage':coverage.to_dict('records'),
      'anchors':anchors.replace({np.nan:None}).to_dict('records'),'taxonomy':taxonomy,'manifest':manifest}
    template=(root/'src/congress_svd/tracker_template.html').read_text()
    data=json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    (root/'reports/senator_issue_tracker.html').write_text(template.replace('__DATA__',data))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of',default='2026-12-02',type=str)
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--root',type=Path,default=Path.cwd())
    args=parser.parse_args();date.fromisoformat(args.as_of)
    run(args.root,args.as_of,args.refresh)
