"""Versioned, read-only study inputs. Only the simulator sees the full design."""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(path=ROOT / 'configs' / 'phase1.yaml'):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if cfg['phase_id'] != 1 or cfg['protocol'] != 'p1.0':
        raise ValueError('Unsupported study version')
    c = cfg['controls']
    assert c['p1_match']['fps'] == [60, 120, 240]
    assert c['p1_match']['frame_offsets'] == [0, .25, .5, 1]
    assert c['p1_match']['sigma_px'] == [0, 1]
    assert len(set(cfg['independence']['roots'])) == 3
    assert cfg['study']['bin_boundaries_mm']==[5,20,50,100]
    assert cfg['study']['contact_decoder']=='global-fixed-v1'
    assert cfg['acceptance']['ideal_max_xy_mm_strictly_below'] <= .1
    assert len(set(cfg['independence']['roles'].values())) == len(cfg['independence']['roles'])
    assert len(set(cfg['independence']['streams'].values())) == len(cfg['independence']['streams'])
    if not __debug__:
        raise RuntimeError('Run Python without -O')
    return cfg


@dataclass(frozen=True)
class Key:
    """All variants of one rally use this key, including sensors and frame rates."""
    root: int
    role: str
    panel: int
    session: int
    parent: int = 0

    def words(self, cfg, stream):
        design = cfg['independence']
        return [self.root, cfg['phase_id'], design['roles'][self.role], self.panel,
                self.session, self.parent, design['streams'][stream]]

    def rng(self, cfg, stream, *substream):
        seq = np.random.SeedSequence([*self.words(cfg, stream), *substream])
        return np.random.Generator(np.random.PCG64(seq))

    def ids(self, cfg):
        prefix = self.words(cfg, 'trajectory')[:-2]
        def opaque(name, values):
            return hashlib.sha256(json.dumps([name, *values]).encode()).hexdigest()[:24]
        return dict(session_id=opaque('session', prefix), rally_id=opaque('rally', prefix),
                    parent_id=opaque('parent', [*prefix, self.parent]))


def suite(cfg, role):
    if role not in ('test', 'gate'):
        raise ValueError('No training or calibration sets are generated in Phase 1')
    label = 'p1_sync_parents' if role == 'test' else 'p1_sensor_sanity_parents'
    panel = cfg['panels'][role]
    return [Key(root, role, panel, i) for root in cfg['independence']['roots']
            for i in range(cfg['planned_per_root'][label])]
