from pathlib import Path
import csv, hashlib, json
p=Path(__file__).resolve().parent
for directory,manifest in [('data','tables'),('reproduce','source')]:
    hashes=json.loads((p/'data'/(manifest+'.sha256.json')).read_text(encoding='utf8'))
    for file,h in hashes.items():
        if hashlib.sha256((p/directory/file).read_bytes()).hexdigest()!=h:raise ValueError('file mismatch: '+file)
    print(manifest,len(hashes),'exact file hashes')
with (p/'data/midterm.csv').open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
for r in rows:
    print(r['fps'],'fps',r['frames_B'],'frames',round(float(r['D_median'])/10,2),'cm',r['n'],'cases')
