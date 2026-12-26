// Offline report print and layout checks. Use a locally installed Chrome/Edge executable.
const fs = require('node:fs'), path = require('node:path');
const { chromium } = require('playwright');
const target=path.resolve(process.argv[2]), executable=process.argv[3];
const input=path.join(target,'Phase1.html');
(async()=>{
 const browser=await chromium.launch({executablePath:executable,headless:true,
    args:['--no-first-run','--disable-background-networking','--disk-cache-dir='+path.resolve('.work/temp/p1print')]});
 try {
    const page=await browser.newPage({viewport:{width:1280,height:1124},locale:'zh-CN'});
    await page.route('**/*',r=>r.abort());
    await page.emulateMedia({media:'print'});
    await page.setContent(fs.readFileSync(input,'utf8'),{waitUntil:'load'});
    const result=await page.evaluate(async()=>{
       await document.fonts.ready;
       let report=[];
       for (const sheet of document.querySelectorAll('section')){
          const art=sheet.querySelector('article');
          const max=sheet.querySelector('footer').getBoundingClientRect().top-art.getBoundingClientRect().top;
          let fs=15.4,gap=1,pad=6.4,lh=1.74;
          const apply=()=>{for (const [name,value] of Object.entries({sz:fs+'px',v:gap,pad:pad+'px',leading:lh}))
              sheet.style.setProperty('--'+name,value)};
          apply();
          const height=()=>art.getBoundingClientRect().height;
          while(height()>max-23 && gap>.74) {pad-=.23;gap-=.035;lh-=.014;apply()}
          while((height()>max-23 || art.scrollWidth>art.clientWidth+1) && fs>12.8){fs-=.1;apply()}
          while(height()<max*.90 && gap<1.36){gap+=.055;pad+=.3;lh+=.017;apply()}
          while(height()>max-20 && fs>12.8){fs-=.1;apply()}
          let overflow=[];
          const ar=art.getBoundingClientRect();
          for (const elem of art.querySelectorAll('h1,h2,p,table,th,td,figure,img')){
             const r=elem.getBoundingClientRect();
             if(r.left<ar.left-1.6||r.right>ar.right+1.6)overflow.push(elem.textContent.slice(0,40));
          }
          report.push({id:sheet.id,title:art.querySelector('h1').innerText,fs:+fs.toFixed(2),
                     free:Math.round(max-height()),overflow,tables:art.querySelectorAll('table').length});
       }
       return {report,valid_images:[...document.images].every(i=>i.naturalWidth>0),
         images:document.images.length,links:document.querySelectorAll('article a').length};
    });
    fs.writeFileSync(path.join(target,'layout.json'),JSON.stringify(result,null,2));
    console.log('Print',result.report.length,'pages;',result.images,'figures; clearance',result.report.map(p=>p.free));
    if(!result.valid_images || result.report.some(p=>p.free<12 || p.overflow.length)) throw Error('Review layout.json');
    fs.writeFileSync(input,'<!DOCTYPE html>\n'+await page.evaluate(()=>document.documentElement.outerHTML));
    const opts={format:'A4',preferCSSPageSize:true,printBackground:true,tagged:true,outline:true};
    await page.pdf({path:path.join(target,'Phase1.pdf'),...opts});
    await page.evaluate(()=>{document.querySelector('section footer strong').innerText='01　/　01';document.title='两台相机差一帧的落点对照 · 中期摘要'});
    await page.pdf({path:path.join(target,'Midterm.pdf'),pageRanges:'1',...opts});
 } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exitCode=1});
