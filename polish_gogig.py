from pathlib import Path

p = Path("src/web_app.py")
s = p.read_text(encoding="utf-8")
Path("src/web_app_before_visual_polish.py").write_text(s, encoding="utf-8")

css = r"""
<style id="gogig-visual-polish">
.gogig-header { display:none!important; }
body { background:#080808!important; color:#f5f5f5!important; }
.gogig-landing { min-height:100vh!important; padding-top:55px!important; }
.gogig-landing img { width:min(300px,72vw)!important; margin-bottom:28px!important; }
.gogig-landing h1 { font-size:clamp(42px,7vw,68px)!important; letter-spacing:7px!important; }
.gogig-landing .sub { margin-bottom:42px!important; }

.gogig-screen { max-width:1180px!important; margin:28px auto!important; }
.gogig-screen .card {
  background:linear-gradient(145deg,#171717,#101010)!important;
  border:1px solid #303030!important; border-radius:18px!important;
  padding:28px!important; box-shadow:0 12px 35px #0008!important;
}
.gogig-screen h2,.gogig-screen h3 { color:#fff!important; }
.gogig-screen .section-number {
  background:#ff6a00!important;color:#fff!important;
  padding:7px 12px!important;border-radius:6px!important;
}
.gogig-screen .metricrow {
  display:grid!important;grid-template-columns:repeat(auto-fit,minmax(190px,1fr))!important;
  gap:16px!important;margin:20px 0!important;
}
.gogig-screen .metricrow > div {
  background:#202020!important;border:1px solid #393939!important;
  border-radius:13px!important;padding:18px!important;
}
.gogig-screen .metric {
  background:#292929!important;color:#ff8a32!important;
  border:0!important;border-left:3px solid #ff6a00!important;
  border-radius:8px!important;padding:12px!important;
  font-size:24px!important;font-weight:800!important;
}
.gogig-screen .small { color:#aaa!important; }
.gogig-screen .result {
  background:#141414!important;border:1px solid #343434!important;
  border-radius:15px!important;padding:22px!important;margin-top:22px!important;
}
.gogig-screen .warning {
  background:#24190e!important;color:#ffc18e!important;
  border:1px solid #75400f!important;border-radius:10px!important;
  padding:15px!important;
}
.gogig-screen .gogig-json {
  background:#111!important;border:1px solid #ff6a00!important;
  border-radius:14px!important;padding:22px!important;margin-top:25px!important;
}
.gogig-screen .gogig-json pre {
  background:#080808!important;color:#b7f7c7!important;
  border:1px solid #333!important;border-radius:10px!important;
  padding:18px!important;font-size:13px!important;
}
.gogig-screen button { border-radius:9px!important; }
.gogig-screen .preview { border-radius:12px!important;border:1px solid #444!important; }
@media(max-width:600px) {
 .gogig-screen .card {padding:17px!important;}
 .gogig-landing {padding:30px 14px!important;}
}
</style>
"""

script = r"""
<script id="gogig-remove-old-hero">
(function(){
  document.querySelectorAll('h1,h2,h3').forEach(function(el){
    if(el.textContent.trim().toLowerCase()==='wallvision ai'){
      let parent=el.parentElement;
      if(parent && !parent.closest('.gogig-landing') && !parent.closest('.gogig-screen')){
        parent.style.display='none';
      }
    }
  });
})();
</script>
"""

if 'id="gogig-visual-polish"' not in s:
    s = s.replace("</head>", css + "\n</head>", 1)

if 'id="gogig-remove-old-hero"' not in s:
    s = s.replace("</body>", script + "\n</body>", 1)

p.write_text(s, encoding="utf-8")
print("GoGig visual polish applied. Backup created.")
