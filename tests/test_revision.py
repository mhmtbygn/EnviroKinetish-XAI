import numpy as np
from envirokinetish import eix
from envirokinetish.hypermotif import adaptive_dictionary

def model():
    return np.array([[0.,.3,0.],[0.,0.,.2],[.1,0.,0.]]),np.array([.1,.2,.3]),np.ones(3),np.ones(3)

def test_integrated_eix():
    K,d,m,W=model(); r=eix.explain_complete(K,d,m,W,[(0,1,.1)],keep=[0],rate_box=(K*.9,K*1.1,d*.9,d*1.1))
    assert r['adaptive']['mean_coverage']>=.95
    assert r['distillation']['retained']==[0,1]
    assert r['distillation']['max_abs_error']<1e-10
    assert 'potential_signs' in r['robust']

def test_removal_direction_and_robust():
    K,d,m,W=model(); box=(K*.9,K*1.1,d*.9,d*1.1)
    r=eix.explain_complete(K,d,m,W,[],removal=[(0,-.02)],rate_box=box,motifs=False)
    assert 'Decreased removal' in eix.render(r)
    r=eix.explain_complete(K,d,m,W,[],removal=[(0,.02)],rate_box=box,motifs=False)
    assert r['robust']['class']=='guaranteed non-increasing'

def test_zero_motif_coverage():
    assert adaptive_dictionary([{'a':0.}])==([],1.)

def test_joint_not_certified():
    K,d,m,W=model(); r=eix.explain_complete(K,d,m,W,[(0,1,.1),(1,2,.1)],rate_box=(K,K,d,d),motifs=False)
    assert r['robust']['class']=='uncertain'
