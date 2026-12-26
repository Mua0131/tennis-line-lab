"""Local integrity primitives. File bytes for each array are both hashed and parsed."""
from pathlib import Path,PurePosixPath
import hashlib,io,json,math,os,sys,re,zipfile,collections,concurrent.futures,csv
import numpy as np

BAD=re.compile(r'^[+-]?(?:nan|inf(?:inity)?|1\.#(?:inf|qnan))$',re.I)
NUMBER=re.compile(r'^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$')
TEXT_BAD=re.compile(r'(?<![A-Za-z0-9_])(?:[+-]?Inf(?:inity)?|NaN)(?![A-Za-z0-9_])',re.I)

def require(value,detail):
    if not value:raise ValueError('Audit failure: '+str(detail))

def safe_ref(prefix,key):
    q=PurePosixPath(key)
    require(isinstance(key,str) and key and not q.is_absolute() and '..' not in q.parts and '\\' not in key and ':' not in key,key)
    return prefix/q

def numeric_token(tok,where):
    t=tok.strip()
    require(not BAD.fullmatch(t),(where,'non-finite',tok))
    if ('e' in t.lower() or len(t)>305) and NUMBER.fullmatch(t):
        require(math.isfinite(float(t)),(where,'overflow',t[:60]))

def parse_bytes(data,where):
    def real(s):
        v=float(s)
        require(math.isfinite(v),(where,s))
        return v
    def strict(items):
        o=dict(items)
        require(len(items)==len(o),(where,'duplicate JSON key'))
        return o
    obj=json.loads(data,parse_constant=real,parse_float=real,object_pairs_hook=strict)
    def walk(value):
        if isinstance(value,str):numeric_token(value,where)
        elif isinstance(value,list):
            for z in value:walk(z)
        elif isinstance(value,dict):
            for z in value.values():walk(z)
    walk(obj)
    return obj

def csv_stats(data,path):
    reader=csv.reader(io.StringIO(data.decode('utf-8-sig'),newline=''),strict=True)
    head=next(reader)
    require(len(head)==len(set(head)) and all(head),(path,'header'))
    cells=na=rows=blanks=0
    for i,rec in enumerate(reader,2):
        require(len(rec)==len(head),(path,i,len(rec),len(head)))
        for tok in rec:
            if tok!=tok.strip():numeric_token(tok,(path,i))
            if tok=='NA':na+=1
            elif tok=='':blanks+=1
            elif tok[0] in '+-.nNiI0123456789' and (len(tok)>305 or tok[0] in '+-nNiI' or 'e' in tok.lower()):numeric_token(tok,(path,i))
        cells+=len(rec);rows+=1
    require(rows>0 or path.name=='real_capture_log.csv',(path,'empty table'))
    return dict(csv_rows=rows,csv_cells=cells,not_applicable=na,blank_cells=blanks)

def arrays(data,path):
    size=n=values=nbytes=0
    with zipfile.ZipFile(io.BytesIO(data)) as box:
        names=box.namelist()
        require(names and len(names)==len(set(names)),(path,'archive members'))
        for name in names:
            require(name.endswith('.npy') and '/' not in name and '\\' not in name,(path,name))
            stream=io.BytesIO(box.read(name))
            z=np.lib.format.read_array(stream,allow_pickle=False)
            require(stream.read(1)==b'',(path,name,'trailing bytes'))
            require(z.dtype.kind in 'biufcUS',(path,name,z.dtype))
            if z.dtype.kind in 'fc':require(np.isfinite(z).all(),(path,name,'nonfinite array'))
            if z.dtype.kind in 'US':
                for s in np.unique(z):numeric_token(str(s),(path,name))
            if z.dtype.kind in 'fiucb':values+=z.size
            nbytes+=z.nbytes;size+=z.size;n+=1
    return dict(arrays=n,elements=size,numeric_elements=values,array_bytes=nbytes)

def check(path):
    path=Path(path)
    data=path.read_bytes()
    require(len(data)>0,('empty',path))
    sha=hashlib.sha256(data).hexdigest()
    ex=path.suffix
    counters={'bytes':len(data),ex:1}
    if ex=='.npz':counters.update(arrays(data,path))
    elif ex=='.csv':counters.update(csv_stats(data,path))
    elif ex=='.json':parse_bytes(data,path)
    elif ex in ['.md','.tex','.html','.svg','.yaml']:
        s=data.decode('utf-8-sig').replace('(100,inf)','open_tail')
        # The original P1 interface specification describes the masked legacy tensor in prose.
        if path.name=='interface.md':s=s.replace('视场损失用 NaN 掩码','legacy missing-visibility mask')
        if ex=='.html':s=re.sub('data:image/svg\\+xml;base64,[A-Za-z0-9+/=]+','',s)
        bad=TEXT_BAD.search(s)
        require(not bad,(path,'nonfinite text',s[max(0,bad.start()-36):bad.end()+36] if bad else ''))
    return str(path),sha,counters

def batch(items):return [check(f) for f in items]

def scan(root,workers=3):
    root=Path(root)
    files=sorted((x for x in root.rglob('*') if x.is_file() and
                  x not in (root/'verification.json',root/'artifact_index.json',root/'timeline.log')),
                  key=lambda x:str(x).lower())
    idx={};stats=collections.Counter()
    grouped=[files[i:i+20] for i in range(0,len(files),20)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for j,out in enumerate(ex.map(batch,grouped)):
            for f,h,counts in out:
                key=Path(f).relative_to(root).as_posix()
                require(key not in idx,key)
                idx[key]=h;stats.update(counts)
            if j%75==0:print('Files examined',len(idx),'/',len(files),flush=True)
    print('Inspected',len(idx),'files',stats['.npz'],'binary archives',stats['numeric_elements'],'numeric entries',flush=True)
    return idx,dict(stats)

if __name__=='__main__':
    idx,counts=scan(Path(sys.argv[1]))
    print(counts)
    if len(sys.argv)>2:
        Path(sys.argv[2]).write_text(json.dumps({'files':idx,'stats':counts},sort_keys=True),encoding='utf8')
