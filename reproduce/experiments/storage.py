"""Filesystem, immutable manifests and repeatable sidecars."""
from pathlib import Path
import hashlib
import json
import sys
import platform
from importlib.metadata import version
import os
from datetime import datetime, timezone
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from src.contracts.io import VERSION
from src.config import ROOT


def now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def digest(path):
    with Path(path).open('rb') as fh:
        return hashlib.file_digest(fh,'sha256').hexdigest()


def manifest(folder):
    base = Path(folder)
    return {p.relative_to(base).as_posix():digest(p) for p in sorted(base.rglob('*')) if p.is_file()}


def verify(folder,index):
    actual = manifest(folder)
    if actual!=index:
        changed = [p for p in actual.keys()|index.keys() if actual.get(p)!=index.get(p)]
        raise RuntimeError(f'Artifact mismatch in {folder} ({changed[:4]})')


def source_index():
    # Publication and package scripts cannot affect inference or numerical tables.
    files = [ROOT/f for f in ['requirements.lock','pyproject.toml']]
    for sub in ['src','experiments','tests','configs','protocols','schemas']:
        files += [f for f in (ROOT/sub).rglob('*') if f.is_file() and f.suffix in ('.json','.py','.md','.yaml','.toml')
                  and 'reporting' not in f.parts]
    return {f.relative_to(ROOT).as_posix():digest(f) for f in sorted(files)}


def parse(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def token(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()[:28]


def vector_array(a,kind=pa.float64()):
    a = np.ascontiguousarray(a)
    return pa.FixedSizeListArray.from_arrays(pa.array(a.ravel(),type=kind),int(np.prod(a.shape[1:])))


def unpack(col,shape):
    return col.combine_chunks().values.to_numpy().reshape(shape)


def table(path,cols,label):
    obj = pa.table(cols).replace_schema_metadata({'version':VERSION,'content':label,'column_units':'SI unless suffix',
                                                  'pixel': 'integer centers; top-left (0,0)'})
    obj.validate(full=True)
    pq.write_table(obj,path,compression='zstd',compression_level=3,use_dictionary=['status'] if 'status' in cols else False)


def platform_info():
    import psutil
    from threadpoolctl import threadpool_info
    deps = {}
    for row in (ROOT/'requirements.lock').read_text(encoding='utf8').splitlines():
        if '==' in row:
            name,want = row.split('==')
            deps[name] = dict(actual=version(name),pinned=want)
    return dict(os=platform.platform(),cpu=platform.processor(),machine=platform.machine(),logical=psutil.cpu_count(),
                physical=psutil.cpu_count(False),total_ram_bytes=int(psutil.virtual_memory().total),python=sys.version,
                deps=deps,threads={k:os.environ.get(k) for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']},
                blas=[{k:v for k,v in r.items() if k!='filepath'} for r in threadpool_info()])
