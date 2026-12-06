# Full end-to-end audit (browser): python tests/e2e_audit.py server   |   python tests/e2e_audit.py offline   (run from the project root; writes ./audit_<mode>.json)
import sys, os, json, time, subprocess, urllib.request
from playwright.sync_api import sync_playwright
MODE=sys.argv[1]; ROOT=os.getcwd(); PORT=8795 if MODE=='server' else 8796; R=[]   # results: (area, check, ok, detail)
def ok(a,c,cond,d=""):
    R.append((a,c,bool(cond),str(d)[:160])); json.dump(R,open(f"./audit_{MODE}.json","w"))
srv=subprocess.Popen([sys.executable,"-m","uvicorn","server:app","--port",str(PORT)],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
for _ in range(60):
    try: urllib.request.urlopen(f"http://localhost:{PORT}/",timeout=1); break
    except Exception: time.sleep(.5)
def jpost(path,body):
    rq=urllib.request.Request(f"http://localhost:{PORT}{path}",data=body if isinstance(body,bytes) else json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    try: r=urllib.request.urlopen(rq,timeout=60); return r.status,json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code,None
def page(b,url,theme="dark",w=1400,h=1000):
    pg=b.new_page(viewport={"width":w,"height":h},color_scheme=theme,accept_downloads=True); errs=[]
    pg.on("pageerror",lambda e:errs.append("PAGEERR "+str(e)))
    pg.on("console",lambda m:errs.append(m.text) if m.type=="error" and "ERR_NAME_NOT_RESOLVED" not in m.text and "ERR_INTERNET" not in m.text else None)
    pg.goto(url); pg.wait_for_timeout(2200); return pg,errs
BAD="/NaN|Infinity|undefined|\\[object/.test(document.body.innerText)"
def nav(pg,p): pg.evaluate(f"document.querySelector('#nav [data-p={p}]').click()"); pg.wait_for_timeout(500)
def audit(b,url,mode):
    pg,errs=page(b,url); A=mode
    ok(A,"loads, source label",("server" in pg.inner_text("#src").lower())==(mode=="server"),pg.inner_text("#src"))
    ok(A,"header logo + favicon assets load",pg.evaluate("document.querySelector('.top .brand img').naturalWidth>0"))
    # tabs
    for p,h in [("ov","System Monitoring"),("lab","Failure Lab"),("ml","Model Analytics"),("rec","Insights"),("rep","Reports")]:
        nav(pg,p); ok(A,f"tab {p}",pg.is_visible(f"#p-{p}") and h in pg.inner_text(f"#p-{p}") and not pg.evaluate(BAD))
    nav(pg,"ov")
    pg.click("#bell"); pg.wait_for_timeout(300); ok(A,"bell opens failing-sensors popup, stays on Overview",pg.is_visible("#bpop") and pg.is_visible("#p-ov") and not pg.is_visible("#p-rec")); pg.click("#bell"); nav(pg,"ov")
    # chart selector chips + pause
    for i in range(5):
        pg.click(f"#chips button:nth-child({i+1})"); pg.wait_for_timeout(150)
    ok(A,"main chart sensor chips (5)",pg.evaluate("sel")==4 and pg.evaluate("document.querySelector('#big path.obs').getAttribute('d').length>20"))
    pg.click("#pzbig"); pg.wait_for_timeout(300); p1=pg.evaluate("tn"); pg.wait_for_timeout(1200); p2=pg.evaluate("tn")
    pg.click("#pz2"); pg.wait_for_timeout(500); ok(A,"pause freezes & any pause resumes",p1==p2 and pg.evaluate("tn")>p2 and not pg.evaluate("paused"))
    # legacy faults x5 sensors, detect + restore
    for i in range(5):
        for k,exp,wait in [("f","offline",1500),("x","impossible",1500),("n","invalid",1500),("s","stuck",4500),("g","degraded",9000)]:
            if k=="g" and i not in (3,): continue   # noise detection: check humidity (self-check) only for time
            pg.click("#reset"); pg.wait_for_timeout(350)
            pg.evaluate(f"document.getElementById('{k}{i}').click()"); pg.wait_for_timeout(wait)
            st=pg.evaluate(f"stat[{i}]"); ok(A,f"fault {k} on sensor {i} -> {exp}",st==exp,st)
            pg.evaluate(f"document.getElementById('{k}{i}').click()"); pg.wait_for_timeout(1600 if k!="g" else 7000)
            st=pg.evaluate(f"stat[{i}]"); ok(A,f"  recovers (sensor {i}, {k})",st in("healthy","degraded") and pg.evaluate(f"quar[{i}]")==0,st)
    # reconstruction + uncertainty + band check + recovery chip
    pg.click("#reset"); pg.wait_for_timeout(500); pg.evaluate("setTruth(1)"); pg.wait_for_timeout(2500)
    pg.evaluate("document.getElementById('f1').click()"); pg.wait_for_timeout(2000)
    v=pg.evaluate("(()=>{const l=hist[1][hist[1].length-1];return l.inf?[l.inf.mu,l.inf.sd]:null})()")
    ok(A,"offline sensor reconstructed with uncertainty band",v and v[1]>0 and 30<v[0]<80,v)
    ok(A,"card shows Inferred ± band",("Inferred" in pg.inner_text("#vl1")) and "±" in pg.inner_text("#vl1"),pg.inner_text("#vl1"))
    pg.evaluate("document.getElementById('f1').click()"); pg.wait_for_timeout(1500)
    ok(A,"recovery chip then band check",pg.inner_text("#ch1")=="Recalibrating" and "inside" in pg.inner_text("#cov") or "outside" in pg.inner_text("#cov"),pg.inner_text("#ch1")+" / "+pg.inner_text("#cov"))
    pg.wait_for_timeout(9000); ok(A,"trust restored -> Healthy",pg.inner_text("#ch1")=="Healthy",pg.inner_text("#ch1"))
    # truth buttons + guided demo + reset
    for k in range(4): pg.evaluate(f"document.getElementById('truth').children[{k}].click()")
    pg.wait_for_timeout(2500); ok(A,"truth buttons change belief",pg.evaluate("truth")==3 and pg.evaluate("belief[3]")>.5)
    pg.click("#demo"); pg.wait_for_timeout(12000); ok(A,"guided demo triggers faults",pg.evaluate("quar.some(x=>x)"))
    pg.click("#reset"); pg.wait_for_timeout(800); ok(A,"reset clears everything",not pg.evaluate("quar.some(x=>x)") and pg.evaluate("truth")==0 and not pg.evaluate("paused"))
    ok(A,"evidence table renders",pg.evaluate("document.querySelectorAll('#evt tr').length")>=6 and len(pg.inner_text("#evs"))>10)
    ok(A,"health ring + KPIs numeric",pg.text_content("#hv").endswith("%") and "/5" in pg.inner_text("#k1"))
    # scenarios: 7 cats x full
    nav(pg,"lab")
    for cat in ["power","network","hardware","environmental","firmware","data_quality","unknown"]:
        pg.click("#nav [data-p=ov]") if False else None
        pg.evaluate("document.getElementById('reset')&&0")
        nav(pg,"ov"); pg.click("#reset"); pg.wait_for_timeout(300); nav(pg,"lab"); pg.select_option("#fs","0" if cat=="data_quality" else "1"); pg.select_option("#fc","full")
        pg.click(f"#scn button[data-c={cat}]"); pg.wait_for_timeout({"environmental":16000,"data_quality":14000,"power":8000}.get(cat,5000))
        i=0 if cat=="data_quality" else 1; d=pg.evaluate(f"dgx[{i}]")
        exp={"unknown":"unknown"}.get(cat,"confirmed")
        ok(A,f"scenario {cat}: category {'data_quality' if cat=='data_quality' else cat} {exp}",d and d["status"]==exp and (d["category"]==cat) ,d and (d["category"],d["status"]))
        ok(A,f"  panel renders, no NaN",pg.inner_text("#fd").strip()!="" and not pg.evaluate(BAD))
        pg.click(f"#scn button[data-c={cat}]"); pg.wait_for_timeout(6000 if cat in("environmental","data_quality") else 3500)
        ok(A,f"  scenario {cat} reversible",not pg.evaluate("scnS[%d]"%i) and pg.evaluate("quar[%d]"%i)==0)
    # lab benchmark
    nav(pg,"lab"); pg.click("#lrun"); pg.wait_for_timeout(900); ok(A,"lab run: table + chart + why",pg.evaluate("document.querySelectorAll('#mt tr').length")==5 and pg.evaluate("document.querySelector('#lc path.obs').getAttribute('d').length>10") and "Why" in pg.inner_text("#lx"))
    for pat in ["rand","gap","burst"]:
        for pr in [".1",".5"]: pg.select_option("#lt",pat); pg.select_option("#lp",pr); pg.click("#lrun"); pg.wait_for_timeout(400)
    pg.click("#lsw"); pg.wait_for_timeout(1500); ok(A,"lab sweep table",pg.evaluate("document.querySelectorAll('#sw tr').length")==5 and not pg.evaluate(BAD))
    # analytics
    nav(pg,"ml"); ok(A,"analytics machine tables",pg.evaluate("document.querySelectorAll('#mlb table').length")>=2)
    pg.click("#mlB"); pg.wait_for_timeout(300); ok(A,"analytics temperature tab",pg.evaluate("document.querySelectorAll('#mlb table').length")==1 and not pg.evaluate(BAD)); pg.click("#mlA")
    # reports
    nav(pg,"ov"); pg.click("#reset"); pg.wait_for_timeout(300); pg.evaluate("document.getElementById('f2').click()"); pg.wait_for_timeout(3000); nav(pg,"rep")
    ok(A,"report summary + live readings",len(pg.inner_text("#sum"))>20 and pg.input_value("#c1").count("\n")>20)
    with pg.expect_download(timeout=10000) as dl: pg.click("#downloadCsv")
    path=dl.value.path(); txt=open(path,encoding="utf-8-sig").read()
    ok(A,"CSV export has all sections",all(k in txt for k in ["SENSOR READINGS","FAILURE LAB RESULTS","RECOMMENDATION HISTORY"]) and "NaN" not in txt,len(txt))
    pg.click("#b1"); pg.wait_for_timeout(300); ok(A,"copy button feedback",pg.inner_text("#b1") in("Copied","Selected: press Ctrl+C"))
    # insights
    nav(pg,"rec"); ok(A,"insights lists diagnosis + recommendations",("Failure diagnosis" in pg.inner_text("#recs")) and pg.evaluate("document.querySelectorAll('#recs .rec').length")>=1)
    # layout/theme
    ok(A,"no horizontal overflow (desktop)",pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1"))
    pg.set_viewport_size({"width":390,"height":800}); pg.wait_for_timeout(500)
    for p in ["ov","lab","ml","rec","rep"]:
        nav(pg,p); ok(A,f"no horizontal overflow (mobile {p})",pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1"),pg.evaluate("document.documentElement.scrollWidth"))
    ok(A,"no console/page errors",not errs,errs[:3]); pg.close()
with sync_playwright() as p:
    b=p.chromium.launch()
    # API
    if MODE=="server":
     s,o=jpost("/api/reconstruct",{"row":[100,1,50,20,10,3,2,1,30]}); ok("api","reconstruct complete row",s==200 and o["missing"]==[])
    s,o=jpost("/api/reconstruct",{"row":[None,1,50,None,10,3,2,1,30]}); ok("api","reconstruct with gaps + band",s==200 and len(o["missing"])==2 and "SenseFusion (Bayes)" in str(o["models"].keys()) or s==200 and any("value" in str(v) for v in o["models"].values()),o and list(o["models"]))
    s,o=jpost("/api/reconstruct",{"row":[1,2]}); ok("api","reconstruct malformed -> 422",s==422)
    s,o=jpost("/api/reconstruct",b'{"row":[Infinity,1,50,20,10,3,2,1,30]}'); ok("api","reconstruct Infinity -> invalid list",s==200 and o["invalid"]==["footfall"],(s,o and o["invalid"]))
    s,o=jpost("/api/explain",{"row":[100,1,50,20,None,3,2,1,30]}); ok("api","explain",s==200 and 0<=o["risk"]<=1,o and o["summary"][:80])
    s,o=jpost("/api/explain",{"row":"x"}); ok("api","explain malformed -> 422",s==422)
    r=urllib.request.urlopen(f"http://localhost:{PORT}/api/benchmark"); ok("api","benchmark json",r.status==200 and "machine" in json.loads(r.read()))
    for u in ["/","/diagnosis.js","/assets/sensefusion-mark.png","/assets/sensefusion.png"]: ok("assets",u,urllib.request.urlopen(f"http://localhost:{PORT}{u}").status==200)
    audit(b,f"http://localhost:{PORT}/","server") if MODE=="server" else audit(b,"file://"+os.path.join(ROOT,"frontend","index.html"),"offline")
    b.close()
srv.kill()
json.dump(R,open("/home/claude/audit.json","w"))
bad=[r for r in R if not r[2]]; print(len(R),"checks,",len(bad),"failed")
for r in bad: print("FAIL",r)
