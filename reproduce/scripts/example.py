"""Regenerate a four-camera public / private / UE sample from an independent GATE key."""
from pathlib import Path
import sys
from src.config import load,suite
from src.simulation.analytic import export
from src.contracts.io import PublicBundle

if __name__=='__main__':
    target = Path(sys.argv[1])
    if target.exists():
        raise FileExistsError('Choose a fresh sample ID')
    cfg = load()
    public,_ = export(target,cfg,suite(cfg,'gate')[0],names=('A','B','C','D'),
                      blocks={'B':[(-.012,.012,0.)],'C':[(.017,.025,.5)]},dropped={('D',2)})
    assert PublicBundle.read(target/'public')==public==PublicBundle.read(target/'public',True)
    print(target,'frames',len(public.frames),'detections',len(public.observations))
