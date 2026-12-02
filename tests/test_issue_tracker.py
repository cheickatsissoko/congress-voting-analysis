import numpy as np
import pandas as pd
from congress_svd.issue_tracker import motion_type, peer_departure, vote_label, annotate


def test_nomination_does_not_become_a_policy_vote_from_agency_name():
    assert motion_type('On the Nomination','PN123','Medicare administrator')=='nomination'


def test_procedure_and_nonbinding_signals_remain_separate():
    assert motion_type('On the Motion to Table','S1','Expand health insurance')=='procedural'
    assert motion_type('On the Cloture Motion','S1','Expand health insurance')=='procedural'
    assert motion_type('On the Amendment','S1','A reserve fund for minimum wages')=='nonbinding_signal'
    assert motion_type('On the Amendment','S1','Expand health insurance')=='amendment'


def test_party_peers_exclude_self_and_ties_are_undefined():
    x=pd.DataFrame({'motion_id':['119:1']*7,'party_code':[100]*7,'cast_code':[1]*4+[6]*3})
    r=peer_departure(x)
    assert not r.peer_comparable.iloc[:4].any()
    assert r.party_departure.iloc[:4].isna().all()
    assert r.party_departure.iloc[4:].eq(1).all()


def test_absence_is_not_nay_or_a_party_departure():
    x=pd.DataFrame({'motion_id':['119:1']*7,'party_code':[100]*7,'cast_code':[1]*6+[9]})
    r=peer_departure(x)
    assert not r.peer_comparable.iloc[-1]
    assert np.isnan(r.party_departure.iloc[-1])
    assert vote_label(0)=='Not a member at vote'
    assert vote_label(9)=='Not voting'
    assert vote_label(np.nan)=='No covered Senate record'


def test_review_applies_to_motion_not_every_vote_on_same_bill():
    r=pd.DataFrame({'congress':[117]*2,'rollnumber':[1,2],'date':['2022-01-01']*2,
        'bill_number':['S1']*2,'vote_question':['On the Motion']*2,
        'vote_desc':['Unrelated original title']*2,'dtl_desc':['']*2,'session':[2]*2,'clerk_rollnumber':[1,2]})
    reviewed=[{'congress':117,'rollnumber':2,'issue_ids':['guns'],'title':'Reviewed gun measure','yea_meaning':'Concur in this package'}]
    taxonomy=[{'issue_id':'guns','pattern':r'firearm'}]
    out=annotate(r,taxonomy,reviewed)
    assert out.motion_id.tolist()==['117:2']
    assert out.iloc[0].motion_type=='reviewed_decision'
    assert out.iloc[0].eligible_candidate
