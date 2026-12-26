"""Offline A4 collator and independent reader. No access to model arrays in this process."""
from pathlib import Path
import hashlib,json,sys,re,warnings
from pypdf import PdfReader,PdfWriter

def need(x,msg):
    if not x:raise RuntimeError(str(msg))

def meta(p):
    return json.loads(p.read_text(encoding='utf8'))

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def norm(s):return ''.join(s.split()).replace('\u200b','')

def short(p):
    return str(p).replace('\\','/').split('runs/')[-1]

def inspect(p,n,vector=False,titles=None):
    obj=PdfReader(str(p))
    need(not obj.is_encrypted and len(obj.pages)==n,('pages',p,n,len(obj.pages)))
    texts=[];urls=[]
    for i,page in enumerate(obj.pages):
        text=norm(page.extract_text())
        need(len(text)>(18 if vector else 96),('text missing',p,i,len(text)))
        if vector:
            need(not len(page.images),('unexpected raster',p))
        else:
            size=page.mediabox
            need(abs(float(size.width)-595)<3 and abs(float(size.height)-842)<3,('non-A4',p,i))
            if titles:need(norm(titles[i]) in text,('title mismatch',p,i,titles[i],text[:65]))
        for x in page.get('/Annots',[]):
            act=x.get_object().get('/A')
            if act and act.get_object().get('/URI'):urls.append(str(act.get_object()['/URI']))
        texts.append(text)
    return dict(pages=n,min_text_characters=min(map(len,texts)),links=len(urls),sha256=sha(p),vectors_only=vector)

def sections(run,out,p1):
    order=[('总述',out,'EXPERIMENTS_REPORT')]
    if p1:order.append(('01　双机位时间差与落点偏移',Path(p1).parent,'Phase1'))
    order.extend([('02　触地重建与误差来源',run/'phase2/report','Phase2'),
                  ('03　不确定性与人工复核',run/'phase3/report','Phase3'),
                  ('04　定向困难样本生成',run/'phase4/report','Phase4'),
                  ('附录 A　开发集失败案例',run/'phase3/cases/dev/report','Phase3_Dev'),
                  ('附录 B　封存集失败案例',run/'phase3/cases/sealed/report','Phase3_Sealed')])
    for name,folder,stem in order:
        pdf=folder/(stem+'.pdf')
        if stem=='Phase1':
            layout=meta(folder/'layout.json')
            page_names=[z.get('title') or '第 '+str(j+1)+' 页' for j,z in enumerate(layout['report'])]
        else:
            d=meta(folder/'edition.json')
            need(d['run']==run.name and d['stem']==stem,folder)
            page_names=d['pages']
        yield name,folder,pdf,page_names

def combine(run,out,p1):
    writer=PdfWriter()
    writer.add_metadata({'/Title':'多目网球近线落点重建实验报告','/Author':'TennisLab','/Subject':'受控仿真与实测准备'})
    writer.page_mode='/UseOutlines'
    index=[]
    for name,folder,pdf,titles in sections(run,out,p1):
        start=len(writer.pages)
        writer.append(str(pdf),import_outline=False)
        need(len(writer.pages)==start+len(titles),pdf)
        head=writer.add_outline_item(name,start,bold=True,is_open=(start==0))
        for i,title in enumerate(titles):
            writer.add_outline_item(title,start+i,parent=head)
        index.append(dict(chapter=name,file=pdf.name,sha256=sha(pdf),first=start+1,last=len(writer.pages)))
    dest=out/'COMPLETE.pdf'
    with dest.open('wb') as s:writer.write(s)
    joined=PdfReader(str(dest))
    need(len(joined.pages)==len(writer.pages),dest)
    need(len([k for k in joined.outline if not isinstance(k,list)])==len(index),'lost chapter bookmarks')
    d=dict(chapters=index,pages=len(joined.pages),sha256=sha(dest),includes_phase1=bool(p1))
    (out/'contents.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Combined',len(index),'chapters,',d['pages'],'A4 pages',flush=True)

def verify(run,out):
    index=meta(out/'contents.json')
    detail={};bt=0
    for name,folder,pdf,titles in sections(run,out,None):
        detail[pdf.stem]=inspect(pdf,len(titles),titles=titles)
        for f in (folder/'figures').glob('*.pdf'):
            detail[pdf.stem+'/'+f.stem]=inspect(f,1,True);bt+=1
    dest=out/'COMPLETE.pdf'
    full=inspect(dest,index['pages'])
    need(full['sha256']==index['sha256'],'book hash')
    total=sum(a['pages'] for a in detail.values() if not a['vectors_only'])
    need(total+13*index['includes_phase1']==index['pages'],'book count')
    joined=PdfReader(str(dest))
    chapters=[x for x in joined.outline if not isinstance(x,list)]
    need(len(chapters)==len(index['chapters']),'outline missing')
    for h,chapter in zip(chapters,index['chapters']):
        need(joined.get_destination_page_number(h)==chapter['first']-1,(h.title,chapter))
        key=Path(chapter['file']).stem
        if key=='Phase1':continue
        need(detail[key]['sha256']==chapter['sha256'],key)
        folder=next(t[1] for t in sections(run,out,None) if t[2].stem==key)
        reader=PdfReader(str(folder/chapter['file']))
        for j,z in enumerate(reader.pages):
            here=joined.pages[chapter['first']-1+j]
            need(norm(here.extract_text())==norm(z.extract_text()),('lost content',key,j))
    print(json.dumps(dict(documents=detail,standalone_vector_files=bt,book=full,bookmarks=len(chapters),
                          unique_result_pages=total),ensure_ascii=True))

if __name__=='__main__':
    mode,run,out=sys.argv[1:4]
    if mode=='write':combine(Path(run),Path(out),sys.argv[4] if len(sys.argv)>4 else None)
    elif mode=='verify':verify(Path(run),Path(out))
    else:raise ValueError(mode)
