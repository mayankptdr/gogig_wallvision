from pathlib import Path
from PIL import Image

p = Path("src/web_app.py")
s = p.read_text(encoding="utf-8")
Path("src/web_app_final_backup.py").write_text(s, encoding="utf-8")

# 1. Make the logo background transparent, preserving orange and white.
logo = Path("static/images/gogig-logo.png")
if logo.exists():
    img = Image.open(logo).convert("RGBA")
    px = img.load()
    for y in range(img.height):
        for x in range(img.width):
            r, g, b, a = px[x, y]
            brightness = max(r, g, b)
            if brightness < 55:
                alpha = int(max(0, min(255, (brightness - 8) * 255 / 47)))
                px[x, y] = (r, g, b, alpha)
    img.save(logo)
    print("Logo background transparency applied.")
else:
    print("WARNING: Logo file not found.")

# Cache-bust the logo URL so browser loads the new transparent image.
s = s.replace(
    '/static/images/gogig-logo.png',
    '/static/images/gogig-logo.png?v=final'
)

# 2. Full-screen model workspaces and professional result image cards.
css = r"""
<style id="gogig-professional-final">
/* Hide all legacy navigation/header elements */
.gogig-header { display:none!important; }

/* Each selected model becomes its own full-screen application view */
.gogig-screen {
  position:fixed!important;
  inset:0!important;
  z-index:99999!important;
  width:100vw!important;
  height:100vh!important;
  height:100dvh!important;
  max-width:none!important;
  margin:0!important;
  padding:28px 20px 60px!important;
  overflow-y:auto!important;
  overflow-x:hidden!important;
  box-sizing:border-box!important;
  background:radial-gradient(ellipse at top,#21170f 0%,#0b0b0b 42%,#070707 100%)!important;
}
.gogig-screen > .card {
  width:min(1100px,100%)!important;
  margin:18px auto!important;
  padding:30px!important;
  background:#141414!important;
  border:1px solid #333!important;
  border-radius:18px!important;
  box-shadow:0 18px 55px #0009!important;
}
.gogig-screen > button.gogig-back {
  position:sticky!important;
  top:0!important;
  z-index:5!important;
  display:block!important;
  margin:0 auto 18px max(calc((100% - 1100px)/2),0px)!important;
  background:#252525!important;
  border:1px solid #444!important;
  color:#ff8a35!important;
}
.gogig-screen h2,.gogig-screen h3 {color:#fff!important}
.gogig-screen p {line-height:1.65}

/* Professional result metric cards */
.gogig-screen .result {
  background:#101010!important;
  border:1px solid #343434!important;
  border-radius:16px!important;
  padding:24px!important;
  margin-top:24px!important;
}
.gogig-screen .metricrow {
  display:grid!important;
  grid-template-columns:repeat(auto-fit,minmax(190px,1fr))!important;
  gap:16px!important;
}
.gogig-screen .metricrow > div {
  background:linear-gradient(145deg,#242424,#171717)!important;
  border:1px solid #393939!important;
  border-radius:12px!important;
  padding:18px!important;
}
.gogig-screen .metric {
  background:#292929!important;
  color:#ff913e!important;
  border-left:3px solid #ff6a00!important;
  border-radius:8px!important;
  padding:12px!important;
  font-size:24px!important;
  font-weight:800!important;
}

/* Image preview cards */
.gogig-screen #yoloPreviewSection,
.gogig-screen #manualPreviewSection {
  margin-top:25px!important;
  padding:22px!important;
  background:#111!important;
  border:1px solid #383838!important;
  border-radius:16px!important;
}
.gogig-screen #yoloPreview,
.gogig-screen #manualPreview {
  display:block!important;
  width:100%!important;
  max-width:900px!important;
  max-height:620px!important;
  height:auto!important;
  object-fit:contain!important;
  margin:18px auto 0!important;
  padding:10px!important;
  background:#080808!important;
  border:1px solid #444!important;
  border-radius:12px!important;
}

/* JSON result viewer */
.gogig-screen .gogig-json {
  margin-top:26px!important;
  padding:24px!important;
  background:#111!important;
  border:1px solid #ff6a00!important;
  border-radius:16px!important;
}
.gogig-screen .gogig-json pre {
  max-height:500px!important;
  overflow:auto!important;
  white-space:pre-wrap!important;
  overflow-wrap:anywhere!important;
  background:#080808!important;
  color:#b8f7c7!important;
  border:1px solid #333!important;
  border-radius:10px!important;
  padding:20px!important;
  font-size:13px!important;
  line-height:1.65!important;
}
.gogig-screen input[type=file] {
  width:min(100%,650px)!important;
  padding:14px!important;
  background:#202020!important;
  border:1px solid #444!important;
  border-radius:10px!important;
}
.gogig-screen canvas {
  max-width:100%!important;
  height:auto!important;
  border:1px solid #444!important;
  border-radius:12px!important;
}
.gogig-screen button {
  border-radius:9px!important;
}
@media(max-width:650px) {
  .gogig-screen {padding:15px 10px 40px!important}
  .gogig-screen > .card {padding:17px!important}
  .gogig-screen .result {padding:15px!important}
  .gogig-screen .gogig-json {padding:14px!important}
}
</style>
"""

if 'id="gogig-professional-final"' not in s:
    s = s.replace("</head>", css + "\n</head>", 1)

p.write_text(s, encoding="utf-8")
print("Professional full-screen model workspace styling applied.")
print("Backup: src/web_app_final_backup.py")
