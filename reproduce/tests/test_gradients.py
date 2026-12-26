from experiments.gradients import run


def test_all_handwritten_derivatives(cfg):
    checks = run(cfg)
    assert len(checks)==36 and all(c['stable_pair'] for c in checks)
