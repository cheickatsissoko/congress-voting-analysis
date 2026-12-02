import numpy as np
import pandas as pd
from congress_svd.prediction import text_fields, bill_groups, temporal_partitions, policy_tags, interactions


def rows():
    return pd.DataFrame({'rollnumber':range(10),'date':pd.date_range('2025-01-01',periods=10).astype(str),
        'bill_number':['S1','S2','S3','S4','S5','S6','S7','S1','S8','S9'],
        'vote_desc':['A proposal']*10,'vote_question':['On passage']*10,'dtl_desc':['']*10})


def test_outcome_fields_never_enter_bill_features():
    r=rows(); before=text_fields(r)
    r['vote_result']='Passed';r['yea_count']=100;r['nominate_mid_1']=999
    pd.testing.assert_series_equal(before,text_fields(r))


def test_temporal_split_purges_previous_bills_and_orders_dates():
    r=rows();r['bill_group']=bill_groups(r)
    split=temporal_partitions(r,{'S2'})
    assert split.loc[1,'split']=='purged_repeat_bill'
    assert split.loc[7,'split']=='purged_repeat_bill'
    groups=[set(split.loc[split.split==s,'bill_group']) for s in ['train','validation','test']]
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    assert split.loc[split.split=='train','date'].max()<split.loc[split.split=='validation','date'].min()
    assert split.loc[split.split=='validation','date'].max()<split.loc[split.split=='test','date'].min()


def test_domains_multilabel_and_do_not_claim_policy_direction():
    assert set(policy_tags('Police release gun owner records'))=={'policing','guns'}
    assert policy_tags('Repeal Medicare')==policy_tags('Expand Medicare')==['healthcare']
    assert policy_tags('To remove armed forces from hostilities')==['military_action']


def test_interactions_condition_boundary_on_bill_context():
    z=np.array([[1.,2.],[1.,2.]])
    context=np.array([[1.,0.],[0.,1.]])
    x=interactions(z,context)
    np.testing.assert_array_equal(x[0],[1,2,1,0,1,0,2,0])
    assert not np.array_equal(x[0],x[1])
