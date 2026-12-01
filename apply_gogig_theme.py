from pathlib import Path

p = Path("src/web_app.py")
s = p.read_text(encoding="utf-8")

css = """
<style>
:root {
  color-scheme: dark;
  --bg:#090909; --panel:#151515; --panel2:#1d1d1d;
  --orange:#ff6a00; --text:#f5f5f5; --muted:#a5a5a5;
}
* { box-sizing:border-box; }
body {
  margin:0!important; background:var(--bg)!important;
  color:var(--text)!important; font-family:Inter,Arial,sans-serif!important;
}
header.gogig-header {
  display:flex; align-items:center; justify-content:space-between;
  gap:20px; padding:16px 5%; background:#101010;
  border-bottom:1px solid #292929; position:sticky; top:0; z-index:99;
}
.gogig-brand {display:flex;align-items:center;gap:14px;font-weight:800;font-size:21px;}
.gogig-brand img {width:115px;height:auto;object-fit:contain;}
.gogig-tag {color:var(--orange);font-size:12px;letter-spacing:2px;}
button {
  background:var(--orange)!important;color:#fff!important;
  border:0!important;border-radius:9px!important;padding:11px 18px!important;
  font-weight:700!important;cursor:pointer;
}
button:hover {filter:brightness(1.12);}
input,select,textarea {
  background:#202020!important;color:white!important;
  border:1px solid #444!important;border-radius:8px!important;padding:10px!important;
}
section, .card, .panel, .result, .metric, .upload-box {
  background:var(--panel)!important;color:var(--text)!important;
  border-color:#303030!important;border-radius:14px!important;
}
h1,h2,h3,h4 {color:#fff!important;}
p,label,small {color:var(--muted);}
a {color:var(--orange);}
img {max-width:100%;}
#yoloPreview,#manualPreview {border-radius:12px;border:1px solid #333;}
</style>
"""

header = """
<header class="gogig-header">
  <div class="gogig-brand">
    <img src="/static/images/gogig-logo.png" alt="GoGig">
    <div>WALLVISION <div class="gogig-tag">AI WALL ANALYSIS</div></div>
  </div>
  <div style="display:flex;gap:10px;flex-wrap:wrap">
    <button onclick="document.getElementById('yoloFile').scrollIntoView({behavior:'smooth'})">MODEL 1 · AI Analysis</button>
    <button onclick="document.getElementById('manualFile').scrollIntoView({behavior:'smooth'})">MODEL 2 · Manual Measure</button>
  </div>
</header>
"""

if "</head>" not in s or "<body>" not in s:
    raise SystemExit("HTML head/body marker not found. No changes made.")

if "gogig-header" not in s:
    s = s.replace("</head>", css + "\n</head>", 1)
    s = s.replace("<body>", "<body>\n" + header, 1)
    p.write_text(s, encoding="utf-8")
    print("GoGig dark/orange theme and navigation added.")
else:
    print("GoGig theme already exists. No duplicate changes made.")
