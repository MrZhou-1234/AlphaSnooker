from __future__ import annotations

import json
from pathlib import Path


def write_replay(path, plan):
    data = json.dumps(plan, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    document = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Snooker AI · 击球仿真回放</title>
<style>
:root{color-scheme:dark;font-family:system-ui,"Microsoft YaHei",sans-serif;background:#101b22;color:#eaf2f5}
body{max-width:1260px;margin:auto;padding:24px}h1{font-size:25px;margin:0 0 6px}p{line-height:1.7;color:#a7bec9}
main{display:grid;grid-template-columns:minmax(320px,1.2fr) minmax(290px,1fr);gap:25px;margin-top:24px}
.card{background:#192b35;border:1px solid #2d4653;border-radius:14px;padding:20px}canvas{width:100%;max-height:74vh;object-fit:contain}
.controls{display:flex;gap:12px;align-items:center}input{flex:1}button{background:#63d7ac;color:#10251d;border:0;padding:10px 16px;border-radius:6px;cursor:pointer}
dl{display:grid;grid-template-columns:1fr 1fr;gap:13px;font-size:15px}dt{color:#a7bec9}dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.note{font-size:13px;border-top:1px solid #2d4653;padding-top:15px}.badge{display:inline-block;color:#63d7ac;font-size:12px;letter-spacing:1px;margin-bottom:15px}
@media(max-width:760px){main{grid-template-columns:1fr}body{padding:14px}}
</style><h1>Snooker AI · 物理规划回放</h1><p>精确到配置参数的仿真预测 · 未经职业比赛水平验证</p>
<main><section class="card"><canvas id="table" width="900" height="1550"></canvas><div class="controls"><button id="play">播放</button><input id="time" type="range" min="0" step="0.01" value="0"><span id="clock">0 s</span></div></section>
<section class="card"><span class="badge">POOLTOOL / PHYSICS SEARCH</span><h2 id="strategy"></h2><dl id="details"></dl><p id="risk"></p><p class="note">轨迹为所选杆的标称仿真，虚线椭圆表示扰动样本中母球终点的坐标范围，不能视为真实球桌的命中保证。左右塞以击球者观察方向、pooltool a 参数为准。相同的杆速在不同球杆、球重和击点下会产生不同球速。</p><p class="note">防守收益采用有限对手回应搜索和几何启发式。袋口、台呢、击球误差必须用实测数据校准；摄像头与机械执行尚未接入。</p></section></main>
<script id="data" type="application/json">__DATA__</script><script>
const plan=JSON.parse(document.getElementById('data').textContent), c=document.getElementById('table'),ctx=c.getContext('2d');
const t=plan.table,p=plan.physics,a=plan.shot,n=plan.nominal,r=plan.robustness;
const col={red:'#e95053',yellow:'#ffd65c',green:'#48ba7b',brown:'#9b6744',blue:'#5096ee',pink:'#ec9dca',black:'#18212a',white:'#f1f3e7'};
const names={white:'白球',red:'红球',yellow:'黄球',green:'绿球',brown:'棕球',blue:'蓝球',pink:'粉球',black:'黑球'};
const strategy={attack:'进攻',safety:'防守',escape:'解球',bank:'翻袋'};
document.getElementById('strategy').textContent=`${strategy[a.intent]||a.intent} · ${names[plan.target_colour]}${a.pocket_id?' → '+a.pocket_id:''}`;
const d=[['目标球',a.target_id],['瞄准角度',a.phi_deg.toFixed(3)+'°'],['球杆速度',a.cue_speed_mps.toFixed(3)+' m/s'],['预测白球初速',plan.execution.predicted_initial_ball_speed_mps.toFixed(3)+' m/s'],['侧塞 a',a.side.toFixed(3)],['高低杆 b',a.top.toFixed(3)],['预计得分 / 犯规',n.points+' / '+n.foul_points],['白球标称落点',n.cue_destination_m?n.cue_destination_m.map(v=>v.toFixed(3)).join(', ')+' m':'落袋'],['扰动样本合法得分率',(100*r.legal_scoring_rate).toFixed(1)+'%'],['扰动样本犯规或失败率',(100*r.foul_or_failure_rate).toFixed(1)+'%'],['扰动样本数',r.samples],['计算耗时',plan.budget.elapsed_seconds.toFixed(2)+' s']];
const dl=document.getElementById('details');for(const [label,value] of d){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=label;dd.textContent=value;dl.append(dt,dd)}
document.getElementById('risk').textContent=`合法得分率的 Wilson 95% 区间：${r.legal_scoring_wilson95.map(v=>(100*v).toFixed(1)+'%').join(' – ')}。样本少时区间较宽。`;
const slider=document.getElementById('time');slider.max=n.duration_seconds;let playing=false,last=0;const margin=.22,scale=Math.min(c.width/(t.width+2*margin),c.height/(t.length+2*margin));
function X(x){return(c.width-t.width*scale)/2+x*scale}function Y(y){return(c.height+t.length*scale)/2-y*scale}
function circle(x,y,r,fill,stroke){ctx.beginPath();ctx.arc(X(x),Y(y),r*scale,0,2*Math.PI);ctx.fillStyle=fill;ctx.fill();if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=2;ctx.stroke()}}
function draw(time){ctx.clearRect(0,0,c.width,c.height);ctx.fillStyle='#553c2d';ctx.fillRect(X(-.12),Y(t.length+.12),(t.width+.24)*scale,(t.length+.24)*scale);ctx.fillStyle='#12644e';ctx.fillRect(X(0),Y(t.length),t.width*scale,t.length*scale);
ctx.strokeStyle='#8ca891';ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(X(0),Y(t.baulk_y));ctx.lineTo(X(t.width),Y(t.baulk_y));ctx.stroke();ctx.beginPath();ctx.arc(X(t.width/2),Y(t.baulk_y),t.d_radius*scale,0,Math.PI);ctx.stroke();
for(const [x,y]of [[0,0],[0,t.length/2],[0,t.length],[t.width,0],[t.width,t.length/2],[t.width,t.length]])circle(x,y,.055,'#08110f');
for(const b of plan.input_state.balls){const path=n.trajectories[b.id]||[];ctx.strokeStyle=b.id==='cue'?'#e5efe8aa':col[b.colour]+'99';ctx.lineWidth=b.id==='cue'?3:2;ctx.beginPath();for(let i=0;i<path.length;i++){const q=path[i];if(i===0)ctx.moveTo(X(q[1]),Y(q[2]));else ctx.lineTo(X(q[1]),Y(q[2]))}ctx.stroke();
let xy=[b.x,b.y];if(path.length){let j=0;while(j+1<path.length&&path[j+1][0]<=time)j++;const q=path[j],z=path[Math.min(j+1,path.length-1)],f=z[0]>q[0]?Math.min(1,(time-q[0])/(z[0]-q[0])):0;xy=[q[1]+f*(z[1]-q[1]),q[2]+f*(z[2]-q[2])];if(n.potted.includes(b.id)&&time>path[path.length-1][0]+.03)continue}
circle(xy[0],xy[1],p.radius,col[b.colour],b.id===a.target_id?'#fff':'#0008');}
const dist=r.cue_destination_distribution;if(dist){const q=dist.coordinate_5_95_percentiles_m,center=dist.mean_m;ctx.setLineDash([6,5]);ctx.strokeStyle='#8affce';ctx.beginPath();ctx.ellipse(X(center[0]),Y(center[1]),Math.max(.008,(q[1][0]-q[0][0])/2)*scale,Math.max(.008,(q[1][1]-q[0][1])/2)*scale,0,0,2*Math.PI);ctx.stroke();ctx.setLineDash([])}
document.getElementById('clock').textContent=time.toFixed(2)+' s';}
slider.addEventListener('input',()=>draw(+slider.value));document.getElementById('play').onclick=()=>{playing=!playing;if(playing&&+slider.value>=+slider.max)slider.value=0;document.getElementById('play').textContent=playing?'暂停':'播放'};
function tick(now){if(playing){slider.value=Math.min(+slider.max,+slider.value+(now-last)/1000);draw(+slider.value);if(+slider.value>=+slider.max){playing=false;document.getElementById('play').textContent='播放'}}last=now;requestAnimationFrame(tick)}draw(0);requestAnimationFrame(tick);
</script></html>"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(document.replace("__DATA__", data), encoding="utf-8")
