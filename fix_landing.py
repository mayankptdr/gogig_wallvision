from pathlib import Path

p = Path("src/web_app.py")
s = p.read_text(encoding="utf-8")
Path("src/web_app_before_landing_fix.py").write_text(s, encoding="utf-8")

css = r"""
<style id="gogig-final-landing">
body {background:#070707!important;color:#fff!important}
.gogig-header {display:none!important}
#gogig-landing {
 min-height:100vh!important;width:100%!important;margin:0!important;
 padding:65px 20px 80px!important;
 display:flex!important;flex-direction:column!important;
 align-items:center!important;justify-content:center!important;
 text-align:center!important;box-sizing:border-box!important;
 background:radial-gradient(ellipse at 50% 35%,#25201c 0%,#111 38%,#070707 75%)!important;
}
#gogig-landing img {
 width:min(340px,75vw)!important;height:auto!important;
 max-height:180px!important;object-fit:contain!important;
 margin:0 auto 28px!important;
 filter:drop-shadow(0 12px 28px #ff6a0030)!important;
}
#gogig-landing h1 {
 color:#fff!important;font-size:clamp(44px,7vw,76px)!important;
 font-weight:900!important;letter-spacing:8px!important;
 margin:0!important;line-height:1.1!important;
}
#gogig-landing .sub {
 color:#ff7418!important;font-size:12px!important;
 letter-spacing:5px!important;margin:16px 0 55px!important;
}
#gogig-landing h2 {
 color:#bdbdbd!important;font-size:17px!important;
 font-weight:500!important;margin:0 0 22px!important;
}
#gogig-landing .gogig-choice {
 width:min(620px,92vw)!important;min-height:105px!important;
 margin:10px auto!important;padding:22px 28px!important;
 display:flex!important;flex-direction:column!important;
 justify-content:center!important;align-items:flex-start!important;
 text-align:left!important;gap:10px!important;
 background:linear-gradient(110deg,#1b1b1b,#111)!important;
 border:1px solid #393939!important;border-left:4px solid #ff6a00!important;
 border-radius:14px!important;box-shadow:0 10px 30px #0007!important;
 transition:transform .2s,border-color .2s,background .2s!important;
}
#gogig-landing .gogig-choice:hover {
 transform:translateY(-4px)!important;border-color:#ff6a00!important;
 background:linear-gradient(110deg,#292019,#151515)!important;
}
#gogig-landing .gogig-choice strong {
 color:#ff791f!important;font-size:19px!important;font-weight:800!important;
}
#gogig-landing .gogig-choice span {
 color:#b8b8b8!important;font-size:13px!important;
}
@media(max-width:600px) {
 #gogig-landing {padding:45px 15px!important}
 #gogig-landing .sub {letter-spacing:3px!important;margin-bottom:38px!important}
 #gogig-landing .gogig-choice {min-height:95px!important;padding:18px!important}
}
</style>
"""

script = r"""
<script id="gogig-hide-legacy-hero">
(function(){
 const landing=document.getElementById('gogig-landing');
 if(!landing) return;

 // Hide every old visible page section located before the new landing page.
 let previous=landing.previousElementSibling;
 while(previous){
   const tag=previous.tagName;
   if(tag!=='SCRIPT' && tag!=='STYLE' && tag!=='LINK'){
     previous.style.setProperty('display','none','important');
     previous.style.setProperty('height','0','important');
     previous.style.setProperty('min-height','0','important');
     previous.style.setProperty('margin','0','important');
     previous.style.setProperty('padding','0','important');
   }
   previous=previous.previousElementSibling;
 }

 // Remove any remaining legacy blue hero/header containing the old title.
 document.querySelectorAll('body *').forEach(el=>{
   if(el===landing || landing.contains(el) || el.closest('#gogig-landing')) return;
   if(el.children.length>5) return;
   const t=(el.innerText||'').trim().toLowerCase();
   if(t.startsWith('wallvision ai') &&
      (t.includes('wall painting measurement') || t.length<100)){
      el.style.setProperty('display','none','important');
   }
 });
})();
</script>
"""

if 'id="gogig-final-landing"' not in s:
    s=s.replace("</head>",css+"\n</head>",1)
if 'id="gogig-hide-legacy-hero"' not in s:
    s=s.replace("</body>",script+"\n</body>",1)

p.write_text(s,encoding="utf-8")
print("Fixed old hero and upgraded GoGig landing page.")
print("Backup saved as src/web_app_before_landing_fix.py")
