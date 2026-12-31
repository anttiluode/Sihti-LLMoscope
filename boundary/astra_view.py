from pathlib import Path
import json
B=Path(__file__).parent
def read(n):
    return json.loads((B/f'astra_{n}.json').read_text())
a=read('behavior')
b=read('geometry')['layers'][16]
q=[b['loo'],b['keep'],b['hint']]+[v['cos'] for v in read('controls').values() if isinstance(v,dict)]
data=json.dumps([a['templates'],a['families'],a['gap'],q])
(B/'astra_view.html').write_text("""<!doctype html><meta charset=utf-8><title>Sihti | The mentioned word</title>
<style>body{margin:5% auto;padding:0 20px;max-width:950px;background:#faf8f3;color:#193345;font:17px/1.5 system-ui}table{width:100%;font:15px monospace;text-align:right;border-collapse:collapse}td,th{padding:9px;border-bottom:1px solid #ccc}td:first-child,th:first-child{text-align:left}select{font:inherit;padding:5px}small{color:#53646a}h1{line-height:1.1}b{color:#087566}</style>
<small>SIHTI / QWEN3-1.7B · 8,640 prompts · exploratory</small>
<h1>How strongly does a mention sway the answer?</h1>
<p>Choose a word family <select id="pick"><option>All five</option></select></p>
<table><thead><tr><th>Prefix A / B</th><th>Cosine</th><th>Gap A</th><th>Gap B</th><th>A − B</th></tr></thead><tbody id="rows"></tbody></table>
<p><b>Cosine</b> measures alignment at the mentioned word after block 16 with the average Note − Ignore direction from the other four families.</p>
<p><b>Gap</b> measures how much mentioning one answer instead of the other shifts their logit difference, averaged over both meaning cues and 24 frames. Positive means the mention pulls the answer toward itself, even when wrong.</p>
<small>Bars show the difference in priming between prefixes. These are natural prompts. They cannot establish which direction caused a change. The frames reuse 12 templates with and without “Now”.</small>
<script>
const [templates,families,gaps,cosines]="""+data+""";
families.forEach(f=>pick.add(new Option(f)));
function draw(){
let j=pick.selectedIndex-1;
function avg(v){return v.reduce((a,b)=>a+b,0)/v.length}
function pool(v){return avg((j<0?v:[v[j]]).flat())}
rows.innerHTML=cosines.map((c,i)=>{
let a=pool(gaps[2*i]),b=pool(gaps[2*i+1]),d=a-b,k=avg(j<0?c:c.slice(2*j,2*j+2));
return '<tr><td>'+templates.slice(i*2,i*2+2).join(' / ')+'</td>'+[k,a,b].map(x=>'<td>'+x.toFixed(2)+'</td>').join('')+'<td style="background:linear-gradient(to right,'+(d<0?'#ffc49f':'#9edbca')+' '+Math.min(100,Math.abs(d)*7)+'%,transparent 0)">'+d.toFixed(2)+'</td></tr>'}).join('')}
pick.onchange=draw;draw()
</script>""",encoding="utf-8")

