import pytest
from src.config import load,suite
from src.physics.impact import Ball, Impact
from src.physics.flight import Trajectory


@pytest.fixture(scope='session')
def cfg():
    return load()


@pytest.fixture(scope='session')
def key(cfg):
    return suite(cfg,'gate')[7]


@pytest.fixture(scope='session')
def flight():
    return Trajectory(.004,Impact([.008,-.02],[22.,1.5,-7.],Ball(),[11.,98.,38.]))
