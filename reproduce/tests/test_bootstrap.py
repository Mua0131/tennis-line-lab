import numpy as np
import pytest
from src.eval.bootstrap import Bootstrap,bounds


@pytest.mark.parametrize('n',[1,2,17,112,503])
def test_exact_bootstrap(n):
    rng = np.random.default_rng(661)
    boot = Bootstrap(n,101,rng)
    assert (boot.w.sum(axis=0)==n).all()
    x = rng.normal(size=n)
    if n>2:
        x[::3] = np.nan
    for q in [0.,.02,.5,.95,1.]:
        records = [np.repeat(x,w) for w in boot.w.T]
        brute = [np.nanquantile(v,q) if np.isfinite(v).any() else np.nan for v in records]
        np.testing.assert_allclose(boot.quantile(x,q),brute,atol=1e-13,equal_nan=True)
    means = [np.nanmean(v) if np.isfinite(v).any() else np.nan for v in records]
    np.testing.assert_allclose(boot.mean(x),means,atol=1e-13,equal_nan=True)
    assert not np.isfinite(bounds(boot.quantile(np.full(n,np.nan)))).any()
    assert not np.any(boot.quantile(np.zeros(n)))
