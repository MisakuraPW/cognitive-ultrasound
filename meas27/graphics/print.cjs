// Offline print and clipping check for our own static file; no sign-ins, profiles, or remote requests.
const path = require("node:path")
const os = require("node:os")
const fs = require("node:fs")
const {pathToFileURL} = require("node:url")
const runtime = path.join(os.homedir(),".cache","codex-runtimes","codex-primary-runtime","dependencies","node","node_modules")
const {chromium}=require(path.join(runtime,"playwright-core"))
const {PDFDocument}=require(path.join(runtime,"pdf-lib"))
;(async()=>{
 const p=path.resolve(process.env.M27_REPORT), file=process.argv[2]
 const chrome=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true})
 try {
  const tab=await chrome.newPage({viewport:{width:1200,height:848}})
  await tab.route('**/*',r=>r.request().url().startsWith('file:')?r.continue():r.abort())
  await tab.goto(pathToFileURL(path.join(p,file+".html")).href)
  await tab.emulateMedia({media:"print"})
  await tab.evaluate(()=>document.fonts.ready)
  const layout=await tab.evaluate(()=>{
   const rect=e=>e.getBoundingClientRect()
   return [...document.querySelectorAll('article')].map(el=>{
    const q=el.querySelector('main'), m=rect(q), footer=rect(el.querySelector('footer'))
    return [el.id,Math.round(footer.top-m.bottom),q.scrollWidth-q.clientWidth,
         [...el.querySelectorAll('img')].filter(im=>im.naturalWidth===0).length]
   })
  })
  console.log(layout)
  const bytes=await tab.pdf({preferCSSPageSize:true,printBackground:true,tagged:true})
  const pdf=await PDFDocument.load(bytes)
  console.log('pages',pdf.getPageCount(),'size',bytes.length)
  if (layout.some(x=>x[1]<4||x[2]>2||x[3]>0)||pdf.getPageCount()!==layout.length)throw Error('layout')
  fs.writeFileSync(path.join(p,file+".pdf"),bytes)
 }finally{await chrome.close()}
})().catch(e=>{console.error(e.message);process.exitCode=1})
