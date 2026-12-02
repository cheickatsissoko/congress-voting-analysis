"""Audit the downloaded official Sweden 2024/25 bulk file; do not infer policy labels.

Usage: python -m congress_svd.oecd_probe .cache/oecd-sweden-202425.zip
"""
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import pandas as pd

COLUMNS=['session','report','vote_id','proposal_point','name','member_id','party','constituency',
         'vote','vote_type','seat','gender','birth_year','date']


def inspect(path, output):
    path,output=Path(path),Path(output)
    with zipfile.ZipFile(path) as z:
        name=z.namelist()[0]
        with z.open(name) as stream:
            data=pd.read_csv(stream,header=None,names=COLUMNS,dtype=str,encoding='utf-8-sig')
    if data.shape[1]!=14 or not data.session.eq('2024/25').all():raise ValueError('Unexpected Swedish bulk schema')
    duplicates=int(data.duplicated(['member_id','vote_id']).sum())
    if duplicates:raise ValueError('Duplicate member/vote keys')
    pd.to_datetime(data.date,errors='raise')
    assert set(data.vote)<= {'Ja','Nej','Avstår','Frånvarande'}
    report={'source_url':'https://data.riksdagen.se/dataset/votering/votering-202425.csv.zip',
      'checked_on':'2026-12-02','sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
      'format':'Headerless UTF-8 CSV in ZIP; 14 columns; member IDs must remain strings',
      'columns':COLUMNS,'records':len(data),'members':data.member_id.nunique(),'rollcalls':data.vote_id.nunique(),
      'first_vote_date':data.date.min(),'last_vote_date':data.date.max(),'parties':sorted(data.party.unique()),
      'vote_counts':data.vote.value_counts().to_dict(),'duplicate_member_vote_keys':duplicates,
      'same_vote_multiple_dates':int((data.groupby('vote_id').date.nunique()>1).sum()),
      'domain_text_available_in_bulk':False,
      'next_join':'Session + report + proposal point to official report/motion text; validate against document API',
      'scope':'Source/schema feasibility audit only; no Swedish predictive model has been fitted'}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


if __name__=='__main__':
    print(json.dumps(inspect(sys.argv[1],Path('data/processed/oecd_sweden_feasibility.json')),ensure_ascii=False,indent=2))
