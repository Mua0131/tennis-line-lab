"""Optional typesetting audit. Use a Python environment with pypdf installed."""
import argparse
import json
from pathlib import Path
from pypdf import PdfReader


def check(path):
    full = PdfReader(path/'Phase1.pdf')
    brief = PdfReader(path/'Midterm.pdf')
    layout = json.loads((path/'layout.json').read_text(encoding='utf8'))
    assert len(full.pages)==len(layout['report'])==13 and len(brief.pages)==1
    assert layout['images']==6 and layout['valid_images']
    assert all(r['free']>=12 and not r['overflow'] for r in layout['report'])
    texts = [p.extract_text() for p in full.pages]
    single = brief.pages[0].extract_text()
    assert min(map(len,texts))>250 and len(single)>250
    assert '0101' in ''.join(single.split()).replace('/','')[-6:]
    links = [a.get_object()['/A']['/URI'] for p in full.pages for a in p.get('/Annots',[]) if '/URI' in a.get_object().get('/A',{})]
    assert sum('elc-evaluation-procedures-v28' in url for url in links)>=1
    figures = {}
    for f in sorted((path/'figures').glob('*.pdf')):
        doc = PdfReader(f)
        page = doc.pages[0]
        assert len(doc.pages)==1 and not len(page.images)
        figures[f.name] = dict(raster_objects=len(page.images),text_chars=len(page.extract_text()))
    assert len(figures)==6
    return dict(report_pages=len(texts),midterm_pages=len(brief.pages),min_text_chars=min(map(len,texts)),
                hyperlinks=len(links),max_horizontal_overflows=max(len(r['overflow']) for r in layout['report']),
                min_clearance_px=min(r['free'] for r in layout['report']),vector_checks=figures)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('report',type=Path)
    options = parser.parse_args()
    print(json.dumps(check(options.report),indent=2))
