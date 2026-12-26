import pytest
from studies.p4design import *
from src.joint.reliability import Reliability
from src.acquisition.public import Public
from dataclasses import replace


def test_exploration_and_order():
    assert np.allclose(REF@BITS,P['challenge_probability'])
    assert np.allclose(HARD@BITS,P['challenge_stress'])
    assert len(set(LABELS))==64
    rng=np.random.default_rng(112)
    c=rng.choice(64,p=REF,size=2000)
    f=BITS[c,0].astype(bool)
    q,rows=allocation(c,f)
    assert q.sum()==pytest.approx(1)
    assert np.all(q>=.25*REF) and q@BITS[:,0]>.20
    for j,row in enumerate(rows):
        b=row['kept_bits']
        u=np.array([LABELS[k][:b]==LABELS[j][:b] for k in c])
        assert row['pooled_n']==u.sum()
        assert row['pooled_bad']==(u&f).sum()
        assert row['pooled_n']>=12
        assert row['smooth']==pytest.approx((f[u].sum()+1)/(u.sum()+2))


def test_balance_and_prefixes():
    for s in SEEDS:
        c=stream(s,'gate',412,2000,REF,True)
        for n in (250,500,1000,2000):
            assert np.array_equal(c[:n],stream(s,'gate',412,n,REF,True))
            assert np.ptp(np.bincount(c[:n],minlength=64))<=1
            d=stream(s,'gate',411,n,REF)
            assert np.array_equal(d,stream(s,'gate',411,2000,REF)[:n])


def test_public_acceptance():
    d,code,kw=source(SEEDS[0],'gate',490,256,HARD)
    p,h=panel(d,**kw)
    assert np.array_equal(BITS[code,0],np.abs(h.g[:,15])<.005)
    assert np.array_equal(BITS[code,1],h.g[:,19]>=30)
    old=usable(p)
    assert old.any()
    h.g.fill(0)
    assert np.array_equal(old,usable(p))
    q=replace(p,valid=np.zeros_like(p.valid),u=np.zeros_like(p.u),feature=np.zeros_like(p.feature))
    assert not usable(q).any()
    assert 'cells' not in p.arrays()


def test_equal_trajectory_weight():
    d,code,kw=source(SEEDS[0],'gate',491,40)
    p,h=panel(d,**kw)
    model=Reliability.fit([(p,h)],.005)
    other=Reliability.fit([(p,h),(p,h)],.005)
    np.testing.assert_allclose(model.mean,other.mean,rtol=1.e-9,atol=1.e-10)
    np.testing.assert_allclose(model.variance,other.variance,rtol=1.e-9,atol=1.e-10)


def test_heldout_keys():
    for seed in SEEDS:
        used=set()
        for role,panelid in [('mine',400),('fit',410),('fit',411),('fit',412),('fit',413),('dev',415),('dev',416),
                             ('cal',420),('test',430),('hard_test',431),('shift',432)]:
            d,c,kw=source(seed,role,panelid,16)
            assert len(set(d.uid))==16 and not used.intersection(d.uid)
            used.update(d.uid)
