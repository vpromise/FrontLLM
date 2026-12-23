"""slides.py ep01 zh 目标.html 视频文件名 —— 把成片做成可翻页的幻灯片：一句话一步，讲完自动停住，方向键翻页。单个 html，播放同目录的 mp4。"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ep, lang, dst, mp4 = sys.argv[1:5]
plan = json.loads((HERE / "frames" / f"{ep}_{lang}" / "plan.json").read_text())
srt = Path(dst).with_suffix(".srt").read_text("utf-8")
sec = lambda s: sum(float(x) * k for x, k in zip(s.replace(",", ".").split(":"), (3600, 60, 1)))
caps = [[*(round(sec(x), 3) for x in b.split("\n")[1].split(" --> ")), " ".join(b.split("\n")[2:])] for b in srt.strip().split("\n\n")]
WIDE = r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]"
clean = lambda s: re.sub(rf"(?<={WIDE}) +(?={WIDE})", "", s).replace("L L Ms", "LLMs").strip()
lines = sorted(plan["lines"].values(), key=lambda v: v["at"])
steps = []
for i, v in enumerate(lines):
    stop = lines[i + 1]["at"] - 0.12 if i + 1 < len(lines) else plan["total"] - 0.08
    steps.append([0 if i == 0 else round(lines[i]["at"] - 0.12, 3), round(stop, 3), clean(" ".join(w for w, _, _ in v["words"]))])
chapters = []
for name, a, b in plan["worlds"]:
    a, b = a / 30, b / 30
    # 章名取这一段里第一条大字标题
    heads = [rows for s, e, _, _, _, rows in plan["texts"] if a - 0.3 <= s < b - 0.5]
    big = [r for r in heads[0] if r[0] == max(q[0] for q in heads[0])] if heads else []
    big = big if name == plan["worlds"][0][0] else big[:1]              # 片名可能分两行
    title = clean((" " if lang == "en" else "").join("".join(s for s, _ in r[2]) for r in big)).rstrip("，,。：: ") or name
    first = next((k for k, s in enumerate(steps) if s[1] > a + 0.6), 0)
    if not chapters or first > chapters[-1][0]:
        chapters.append([first, title])
W = {"zh": dict(start="按 → 或点击开始", help=["→ / 空格：下一步", "←：上一步", "↑ ↓：换章节", "C：字幕", "N：讲稿", "A：连续播放", "M：静音", "F：全屏", "H：帮助"], auto="连续播放", step="逐步播放", muted="已静音", unmuted="有声"),
     "en": dict(start="Press → or click to start", help=["→ / space: next step", "←: previous step", "↑ ↓: change chapter", "C: captions", "N: script", "A: play through", "M: mute", "F: full screen", "H: help"], auto="Play through", step="Step by step", muted="Muted", unmuted="Sound on")}[lang]
title = clean("".join(s for s, _ in max(plan["texts"][0][5], key=lambda r: r[0])[2]))
data = json.dumps({"steps": steps, "chapters": chapters, "caps": caps, "w": W}, ensure_ascii=False).replace("</", "<\\/")
Path(dst).write_text("""<!doctype html><html lang="%s"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>%s</title>
<style>
*{box-sizing:border-box}html,body{margin:0;height:100%%;background:#05070D;color:#fff;font:16px/1.5 "Helvetica Neue","PingFang SC",system-ui,sans-serif;overflow:hidden}
#stage{position:absolute;inset:0;display:grid;place-items:center;cursor:pointer}video{width:100%%;height:100%%;object-fit:contain;display:block}
#bar{position:absolute;left:0;right:0;bottom:0;padding:26px 22px 14px;display:flex;gap:3px;align-items:flex-end;opacity:0;transition:opacity .25s;background:linear-gradient(transparent,#000a)}
body.on #bar,#bar:focus-within{opacity:1}#bar button{all:unset;flex:1;height:14px;display:flex;align-items:center;cursor:pointer;min-width:2px}#bar button i{display:block;width:100%%;height:3px;border-radius:2px;background:#fff4}
#bar button.c{margin-left:9px}#bar button.done i{background:#1FD6C4}#bar button.now i{background:#FF9440;height:6px}#bar button:focus-visible i{outline:2px solid #fff}
#name{position:absolute;left:22px;bottom:46px;opacity:0;transition:opacity .25s;font-size:15px;color:#ffffffd0;text-shadow:0 1px 4px #000}body.on #name{opacity:1}
#cap{position:absolute;left:8%%;right:8%%;bottom:7%%;text-align:center;font-size:clamp(16px,2.1vw,34px);font-weight:500;pointer-events:none}#cap span{background:#000b;padding:.18em .6em;border-radius:.3em;-webkit-box-decoration-break:clone;box-decoration-break:clone}
#note{position:absolute;right:0;top:0;bottom:0;width:min(420px,40vw);background:#0B101Cf2;padding:26px;overflow:auto;display:none;font-size:18px}body.note #note{display:block}#note p{margin:0 0 .8em;color:#fff7}#note p.now{color:#fff}
#card{position:absolute;inset:0;display:grid;place-items:center;pointer-events:none}#card div{background:#000b;border-radius:14px;padding:18px 28px;text-align:left;line-height:1.9}#card:empty{display:none}#more{position:absolute;right:20px;top:16px;color:#fff;opacity:0;transition:opacity .3s;font-size:15px;background:#0008;padding:4px 12px;border-radius:8px}#more.on{opacity:1}
#next{position:absolute;right:26px;bottom:52px;width:14px;height:14px;border-right:3px solid #FF9440;border-bottom:3px solid #FF9440;transform:rotate(-45deg);opacity:0;transition:opacity .3s}body.wait #next{opacity:.9}
</style><body><div id="stage"><video src="%s" preload="auto" playsinline></video></div><div id="cap"></div><div id="next"></div><div id="name"></div><div id="bar"></div><aside id="note"></aside><div id="card"></div><div id="more"></div>
<script>
const D=%s,v=document.querySelector("video"),$=i=>document.getElementById(i),B=document.body;let k=0,auto=false,cap=false,started=false,hide,jumping=false;
const chap=i=>{let c=0;D.chapters.forEach((x,j)=>{if(x[0]<=i)c=j});return c};
D.steps.forEach((s,i)=>{const b=document.createElement("button");b.innerHTML="<i></i>";b.title=s[2];b.setAttribute("aria-label",s[2]);if(i&&D.chapters.some(c=>c[0]==i))b.className="c";b.onclick=e=>{e.stopPropagation();go(i);b.blur()};$("bar").append(b);const p=document.createElement("p");p.textContent=s[2];$("note").append(p)});
const btn=[...$("bar").children],par=[...$("note").children];
function mark(){btn.forEach((b,i)=>{b.classList.toggle("done",i<k);b.classList.toggle("now",i==k)});par.forEach((p,i)=>p.classList.toggle("now",i==k));if(B.classList.contains("note"))par[k].scrollIntoView({block:"center"});$("name").textContent=D.chapters[chap(k)][1]+"  ·  "+(k+1)+" / "+D.steps.length;location.replace("#"+(k+1))}
function play(){started=true;$("card").innerHTML="";B.classList.remove("wait");v.play().catch(()=>{})}
function go(i){k=Math.max(0,Math.min(D.steps.length-1,i));jumping=true;v.currentTime=D.steps[k][0];mark();play()}
function next(){if(!started){go(k);return}if(v.paused&&v.currentTime<D.steps[k][1]-.15){play();return}if(k+1<D.steps.length){if(v.paused&&Math.abs(v.currentTime-D.steps[k][1])<.2){k++;mark();play()}else go(k+1)}}
function prev(){go(v.currentTime-D.steps[k][0]>1.5&&!v.paused?k:k-1)}
function say(s){$("more").textContent=s;$("more").classList.add("on");clearTimeout(say.t);say.t=setTimeout(()=>$("more").classList.remove("on"),1300)}
v.addEventListener("seeked",()=>jumping=false);
(function tick(){const t=v.currentTime;if(started&&!jumping&&!v.paused&&t>=D.steps[k][1]){if(auto&&k+1<D.steps.length){k++;mark()}else{v.pause();if(k+1<D.steps.length)B.classList.add("wait")}}
const c=cap&&D.caps.find(c=>t>=c[0]&&t<c[1]);const s=c?c[2]:"";if($("cap").textContent!=s){$("cap").innerHTML="";if(s){const e=document.createElement("span");e.textContent=s;$("cap").append(e)}}requestAnimationFrame(tick)})();
function wake(){B.classList.add("on");clearTimeout(hide);hide=setTimeout(()=>B.classList.remove("on"),1800)}
addEventListener("mousemove",wake);$("stage").onclick=next;
function help(){$("card").innerHTML=$("card").innerHTML?"":"<div>"+D.w.help.join("<br>")+"</div>"}
addEventListener("keydown",e=>{if(e.metaKey||e.ctrlKey||e.altKey)return;const K=e.key;if(K=="ArrowRight"||K=="PageDown"||K==" "||(K=="Enter"&&e.target==B)){e.preventDefault();if(K==" "&&started&&!v.paused){v.pause()}else next()}
else if(K=="ArrowLeft"||K=="PageUp"){e.preventDefault();prev()}else if(K=="ArrowUp"||K=="ArrowDown"){e.preventDefault();const c=chap(k)+(K=="ArrowDown"?1:-1);if(D.chapters[c])go(D.chapters[c][0]);wake()}
else if(K=="Home")go(0);else if(K=="End")go(D.steps.length-1);else switch(K.toLowerCase()){case"c":cap=!cap;break;case"n":B.classList.toggle("note");mark();break;case"a":auto=!auto;say(auto?D.w.auto:D.w.step);if(auto&&started&&v.paused)next();break;case"m":v.muted=!v.muted;say(v.muted?D.w.muted:D.w.unmuted);break;case"f":document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();break;case"h":case"?":help()}});
k=Math.max(0,Math.min(D.steps.length-1,(parseInt(location.hash.slice(1))||1)-1));v.addEventListener("loadedmetadata",()=>{v.currentTime=k?D.steps[k][0]:Math.min(5.4,D.steps[0][1]);mark();$("card").innerHTML="<div>"+D.w.start+"</div>"},{once:true});
</script></html>""" % (lang, title, mp4, data), "utf-8")
print(dst, len(steps), "步", "|".join(c[1] for c in chapters))
