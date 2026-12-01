from pathlib import Path

p = Path("src/web_app.py")
s = p.read_text(encoding="utf-8")

# Backup before modifying
backup = Path("src/web_app_before_screens.py")
backup.write_text(s, encoding="utf-8")

# Ensure static assets are served
if "from fastapi.staticfiles import StaticFiles" not in s:
    s = s.replace(
        "from fastapi.responses import HTMLResponse, FileResponse",
        "from fastapi.responses import HTMLResponse, FileResponse\nfrom fastapi.staticfiles import StaticFiles"
    )

if 'app.mount("/static"' not in s:
    s = s.replace(
        'app = FastAPI(title="WallVision AI")',
        'app = FastAPI(title="GoGig WallVision")\napp.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")'
    )

# Add screen-based application navigation and JSON viewer
if "gogig-screen-controller" not in s:
    additions = r"""
<style>
body {background:#080808!important;color:#f5f5f5!important}
.gogig-landing {
 min-height:calc(100vh - 30px);display:flex;flex-direction:column;
 justify-content:center;align-items:center;text-align:center;padding:35px 20px;
 background:radial-gradient(ellipse at center,#202020 0%,#090909 65%);
}
.gogig-landing img {width:min(260px,65vw);height:auto;object-fit:contain;margin-bottom:25px}
.gogig-landing h1 {font-size:clamp(36px,6vw,62px);letter-spacing:5px;margin:0;color:white!important}
.gogig-landing .sub {color:#ff6a00;letter-spacing:4px;font-size:12px;margin:12px 0 48px}
.gogig-landing h2 {font-size:17px;color:#aaa!important;font-weight:400;margin-bottom:24px}
.gogig-choice {
 width:min(560px,92vw);padding:23px!important;margin:10px auto!important;
 display:flex;flex-direction:column;gap:9px;text-align:left;
 background:#151515!important;border:1px solid #393939!important;
 border-radius:15px!important;transition:.2s;
}
.gogig-choice:hover {border-color:#ff6a00!important;transform:translateY(-2px)}
.gogig-choice strong {font-size:19px;color:#ff6a00}
.gogig-choice span {font-size:13px;color:#aaa}
.gogig-back {margin:22px 0!important;background:#292929!important}
.gogig-json {
 margin-top:24px;padding:18px;background:#101010;border:1px solid #383838;
 border-radius:12px;color:white;
}
.gogig-json pre {
 white-space:pre-wrap;overflow-wrap:anywhere;max-height:440px;overflow:auto;
 background:#050505;color:#b8f7c5;padding:16px;border-radius:8px;
 font-size:12px;line-height:1.5;
}
.gogig-json button {margin:5px 8px 5px 0}
.gogig-screen {max-width:1150px;margin:25px auto;padding:0 16px}
.gogig-screen .card {width:100%}
</style>
<script id="gogig-screen-controller">
(function(){
 const main=document.querySelector('main');
 const header=document.querySelector('.gogig-header');
 if(!main) return;

 const yolo=document.getElementById('yoloFile')?.closest('.card');
 const manual=document.getElementById('manualFile')?.closest('.card');
 if(!yolo || !manual) return;

 const landing=document.createElement('section');
 landing.id='gogig-landing';
 landing.className='gogig-landing';
 landing.innerHTML=`
   <img src="/static/images/gogig-logo.png" alt="GoGig Logo">
   <h1>WALLVISION</h1>
   <div class="sub">AI WALL PAINTING ANALYSIS</div>
   <h2>Select a model to get started</h2>
   <button class="gogig-choice" id="choose-yolo">
     <strong>01 &nbsp; AI Analysis</strong>
     <span>Automatic painting detection and segmentation using YOLO</span>
   </button>
   <button class="gogig-choice" id="choose-manual">
     <strong>02 &nbsp; Reference-Based Measurement</strong>
     <span>Measure physical dimensions using a 20 × 20 cm reference sheet</span>
   </button>
 `;
 main.parentNode.insertBefore(landing,main);
 main.style.display='none';
 if(header) header.style.display='none';

 const yoloScreen=document.createElement('section');
 yoloScreen.className='gogig-screen';
 yoloScreen.id='gogig-yolo-screen';
 yoloScreen.style.display='none';

 const manualScreen=document.createElement('section');
 manualScreen.className='gogig-screen';
 manualScreen.id='gogig-manual-screen';
 manualScreen.style.display='none';

 function backButton(){
   const b=document.createElement('button');
   b.className='gogig-back';
   b.textContent='← Back to model selection';
   b.onclick=()=>{
     yoloScreen.style.display='none';
     manualScreen.style.display='none';
     landing.style.display='flex';
     window.scrollTo({top:0,behavior:'smooth'});
   };
   return b;
 }

 yoloScreen.appendChild(backButton());
 yoloScreen.appendChild(yolo);
 manualScreen.appendChild(backButton());
 manualScreen.appendChild(manual);

 main.parentNode.insertBefore(yoloScreen,main.nextSibling);
 main.parentNode.insertBefore(manualScreen,yoloScreen.nextSibling);

 document.getElementById('choose-yolo').onclick=()=>{
   landing.style.display='none';
   manualScreen.style.display='none';
   yoloScreen.style.display='block';
   window.scrollTo(0,0);
 };
 document.getElementById('choose-manual').onclick=()=>{
   landing.style.display='none';
   yoloScreen.style.display='none';
   manualScreen.style.display='block';
   window.scrollTo(0,0);
 };
})();
</script>
"""
    s = s.replace("</body>", additions + "\n</body>", 1)

# Add reusable JSON panel helper to existing JavaScript
if "function renderGogigJSON" not in s:
    helper = r"""
function renderGogigJSON(card, mode, data) {
    let panel = document.getElementById(mode + 'JsonPanel');
    if (!panel) {
        panel = document.createElement('div');
        panel.id = mode + 'JsonPanel';
        panel.className = 'gogig-json';
        panel.innerHTML = `
          <h3>JSON Response</h3>
          <p class="small">Machine-readable response returned by this analysis.</p>
          <button type="button" class="copy-json">Copy JSON</button>
          <button type="button" class="download-json">Download JSON</button>
          <pre></pre>`;
        card.appendChild(panel);
        panel.querySelector('.copy-json').onclick = async () => {
            await navigator.clipboard.writeText(panel.dataset.json);
            panel.querySelector('.copy-json').textContent = 'Copied!';
        };
        panel.querySelector('.download-json').onclick = () => {
            const blob = new Blob([panel.dataset.json], {type:'application/json'});
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href=url;
            a.download='wallvision_' + mode + '_result.json';
            a.click();
            URL.revokeObjectURL(url);
        };
    }
    const formatted = JSON.stringify(data, null, 2);
    panel.dataset.json = formatted;
    panel.querySelector('pre').textContent = formatted;
    panel.style.display = 'block';
}
"""
    marker = "const refUI=setupCanvas('referenceCanvas','referenceCount');"
    if marker not in s:
        raise SystemExit("Could not find JavaScript insertion point. Original file is backed up.")
    s = s.replace(marker, helper + "\n" + marker, 1)

# Add JSON render calls after each response is parsed
needle = "const data=await response.json();"
if s.count(needle) >= 2:
    first = s.find(needle)
    s = s[:first] + s[first:].replace(
        needle,
        needle + "\n        renderGogigJSON(document.getElementById('yoloFile').closest('.card'),'yolo',data);",
        1
    )
    second = s.find(needle, first + len(needle) + 30)
    if second != -1:
        s = s[:second] + s[second:].replace(
            needle,
            needle + "\n        renderGogigJSON(document.getElementById('manualFile').closest('.card'),'manual',data);",
            1
        )
else:
    raise SystemExit("Expected two response parsing statements. Original file is backed up.")

p.write_text(s, encoding="utf-8")
print("SUCCESS: Two-screen GoGig UI and JSON viewer added.")
print("Backup: src/web_app_before_screens.py")
