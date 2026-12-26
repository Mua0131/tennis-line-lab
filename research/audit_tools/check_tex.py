"""Compile the nine booktabs collections offline with an installed Tectonic bundle."""
from pathlib import Path
import subprocess,json,hashlib,sys,shutil,re,argparse
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parents[1]
template=r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{booktabs}
\setlength{\textwidth}{455pt}
\setlength{\oddsidemargin}{-1pt}
\setlength{\textheight}{700pt}
\setlength{\topmargin}{-28pt}
\begin{document}
\input{tables.tex}
\end{document}
"""
def check(exe,results):
    report={}
    for z in sorted(results.rglob('*.tex')):
        key=z.relative_to(results).as_posix()
        with TemporaryDirectory() as t:
            work=Path(t)
            (work/'main.tex').write_text(template,encoding='utf8')
            shutil.copyfile(z,work/'tables.tex')
            p=subprocess.run([exe,'--untrusted','--only-cached','--keep-logs','main.tex'],
                             cwd=work,capture_output=True,encoding='utf8',errors='replace')
            if p.returncode:raise RuntimeError(key+' '+p.stderr[-760:])
            log=(work/'main.log').read_text(encoding='utf8',errors='replace')
            with (work/'main.pdf').open('rb') as f:
                if f.read(5)!=b'%PDF-':raise RuntimeError('missing PDF for '+key)
            pages=re.search(r'Output written on .*?\((\d+) page',log)
            if not pages or re.search(r'Overfull|^! |Too many unprocessed floats|Missing character:',log,re.M):
                raise RuntimeError('Review TeX log '+key)
            report[key]=dict(pages=int(pages[1]),tables=z.read_text(encoding='utf8').count(r'\begin{table}'),
                             source_sha256=hashlib.sha256(z.read_bytes()).hexdigest())
            print(key,report[key]['pages'],'pages')
    if len(report)!=9:raise RuntimeError('Missing booktabs sources')
    return dict(files=report,compiled=len(report),overfull_boxes=0,
                total_tables=sum(x['tables'] for x in report.values()),width_pt=455)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tectonic',default=shutil.which('tectonic'))
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if not a.tectonic:p.error('Install Tectonic with a cached TeX bundle first.')
    data=check(a.tectonic,root/'results')
    if a.out:
        with a.out.open('x',encoding='utf8') as f:f.write(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print('PASS',data['total_tables'],'booktabs tables')
