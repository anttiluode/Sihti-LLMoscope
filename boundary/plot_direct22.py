from pathlib import Path
import json

d = Path(__file__).parent
rows = json.loads((d / "direct22.json").read_text())
ref = json.loads((d / "reference22.json").read_text())
cue = json.loads((d / "cue_bias.json").read_text())
for r in rows:
    p = ref[r["task"]][r["pair"]]
    for k, v in r["runs"].items():
        b = {"a15W14": "B1", "a14W15": "B2"}.get(k.split("_")[0], "clean")
        v["end"] = (p[b] - p[k]) / p["clean"]
html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Sihti · Opposing heads</title>
<style>body{background:#101b28;color:#e3ecf2;max-width:850px;margin:4vh auto;padding:16px;font:16px/1.5 system-ui}h1{font:42px Georgia}select{background:#273c51;border:0;color:white;font:inherit;padding:9px;margin:3px}p{color:#bacbd6}b{color:#68dfc7}strong{color:#ffb574}svg{width:100%}section{border-top:1px solid #495663;margin-top:22px;padding-top:16px}input{width:100%;accent-color:#68dfc7}</style>
<b>SIHTI · QWEN3-1.7B · BLOCK 22</b><h1>One value, two directions</h1>
<select id=w><option>light</option><option>hard</option></select>
<select id=pos><option value=L>Final token</option><option value=O>Ambiguous word</option></select>
<select id=swap><option>Native attention</option><option>Swap attention</option></select>
<p>Each line connects one prompt pair’s direct projection to the measured effect after the rest of the model runs. Positive means the answer contrast weakened. Units are percentage points of clean contrast.</p>
<b>H14 output weights</b> · <strong>H15 output weights</strong>
<svg id=chart viewBox="0 0 760 260"></svg><div id=stats></div>
<section><b>What does the model prefer without a sense cue?</b><p id=bare></p>
<p>Slide through the blocks. Values below show the mean answer margin for each cue over 24 prompts. Earlier blocks use a logit lens.</p>
<input id=depth type=range min=0 max=27 value=27><div id=detail></div></section>
<p>The direct estimate uses the clean final RMS scale and skips downstream updates. Swapped runs use their matching swapped baseline for the final effect. This measures answer preferences, not copying.</p>
<script>
const [rows,cue]=DATA,$=s=>document.getElementById(s),mean=a=>a.reduce((s,v)=>s+v,0)/a.length,fmt=x=>x.toFixed(3)
function draw(){
let w=$('w').value,d=+$('depth').value,txt='',svg='',sets=[14,15].map(h=>rows.filter(r=>r.task===w).map(r=>r.runs['a'+($('swap').selectedIndex?29-h:h)+'W'+h+'_'+$('pos').value]))
let peak=Math.max(...sets.flat().flatMap(v=>[Math.abs(v.direct),Math.abs(v.end)])),y=x=>121-100*x/peak
sets.forEach((s,i)=>{let color=['#68dfc7','#ffb574'][i],x=65+i*380
svg+='<path stroke="#8698ac" d="M'+(x-22)+' 121h294"/><text fill="white" x="'+(x-20)+'" y="249">Direct</text><text fill="white" x="'+(x+214)+'" y="249">Final</text>'
for(let v of s)svg+='<path stroke="'+color+'" opacity=".35" stroke-width="2" d="M'+x+' '+y(v.direct)+' L'+(x+245)+' '+y(v.end)+'"/>'
txt+='H'+(14+i)+' mean &nbsp; '+fmt(100*mean(s.map(v=>v.direct)))+' → '+fmt(100*mean(s.map(v=>v.end)))+'<br>'})
$('chart').innerHTML=svg;$('stats').innerHTML=txt
let a=cue.filter(v=>v.word===w),b=a.filter(v=>v.cue==='bare'),ans=w==='light'?['heavy','dark']:['soft','easy']
$('bare').textContent='Margin = '+ans.join(' minus ')+'. Across six bare prompts, '+ans[0]+' wins '+b.filter(v=>v.margin[27]>0).length+' times. Mean margin '+fmt(mean(b.map(v=>v.margin[27])))+'.'
$('detail').textContent='Block '+d+' · '+[...new Set(a.map(v=>v.cue))].slice(1).map(c=>c+' '+fmt(mean(a.filter(v=>v.cue===c).map(v=>v.margin[d])))).join(' / ')
}
document.querySelectorAll('select,input').forEach(el=>el.oninput=draw);draw()
</script>"""
(d / "direct22.html").write_text(
    html.replace("DATA", json.dumps([rows, cue])), encoding="utf8"
)
