"""Render immutable Phase 1 records without recomputing or selecting any model."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd
from src.config import ROOT
from src.contracts.io import dump
from experiments.storage import digest,manifest,parse,verify
from .paper import render
from .plots import plot_all
from .tables import write_all


def pdf(out,required):
    chrome = next((p for p in [os.getenv('CHROME_PATH'),shutil.which('google-chrome'),shutil.which('chromium'),
                         'C:/Program Files/Google/Chrome/Application/chrome.exe',
                         'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'] if p and Path(p).is_file()),None)
    node = shutil.which('node')
    can_print = (chrome and node and subprocess.run([node,'-p',"require.resolve('playwright')"],
                cwd=ROOT/'scripts',stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0)
    if not can_print:
        if required:
            raise RuntimeError('Missing local Chrome / Node / Playwright. See README.')
        print('PDF typesetting skipped: missing browser or Playwright. Figure PDFs, HTML, Markdown and TeX are ready.')
        return False
    subprocess.run([node,str(ROOT/'scripts/print.cjs'),str(out),str(chrome)],cwd=ROOT,check=True)
    return True


def publish(root,out,require_pdf):
    comp = parse(root/'complete.json')
    for key in ('tables','private','scored','predictions'):
        file = root/(key+'.sha256.json')
        if digest(file)!=comp['numerical_results'][key]:
            raise RuntimeError('Index mismatch: '+key)
        verify(root/key,parse(file))
    cert = parse(root/'accepted.json')
    verify(root/'gate',cert['artifacts'])
    if not (root/'verified_numerical.json').exists():
        subprocess.run([sys.executable,'-B','-u',str(ROOT/'scripts/verify.py'),str(root),'--numeric-only'],check=True)
    out.mkdir(parents=True,exist_ok=False)
    data = pd.read_csv(root/'tables/pooled.csv',float_precision='round_trip')
    bins = pd.read_csv(root/'tables/decisions.csv',dtype={'repeat':str},float_precision='round_trip')
    charts = plot_all(data,bins,out/'figures',root/'gate/example')
    tabs = write_all(out/'tables',data,bins)
    total = render(root,out,data,bins)
    printed = pdf(out,require_pdf)
    dump(out/'edition.json',dict(figures=charts,tables=tabs,pages=total,printed=printed,run_id=root.name,
         summary_sha=digest(root/'tables/pooled.csv'),numerical_audit_sha=digest(root/'verified_numerical.json'),
         publication_sources={str(f.relative_to(ROOT).as_posix()):digest(f) for f in [
             *sorted((ROOT/'src/reporting').glob('*.py')),ROOT/'src/reporting/report.css',ROOT/'scripts/print.cjs']}))
    dump(out/'files.sha256.json',manifest(out))
    print(out,'graphics',len(charts),'tables',tabs,'pages',total,flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('--dest',type=Path)
    ap.add_argument('--require-pdf',action='store_true')
    a = ap.parse_args()
    publish(a.run.resolve(),(a.dest or a.run/'report').resolve(),a.require_pdf)
