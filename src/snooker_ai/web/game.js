import {TableScene} from './scene.js';
import {renderStrokeLabels} from './stroke_labels.js';
import {LayoutEditor} from './layout_editor.js';
import {LandingRegionEditor} from './landing_region.js';
import {firstContact,safeCue} from './aiming.js';
const $=id=>document.getElementById(id),cn={red:'红球',yellow:'黄球',green:'绿球',brown:'棕球',blue:'蓝球',pink:'粉球',black:'黑球',white:'母球'},phaseNames={red:'红球回合',colour:'彩球回合',clearance:'依序清彩',respotted_black:'争黑',finished:'本局结束'};
const decisions={accept:'自己从现有球位打',play_again:'让犯规方从现位重打',replace:'复位，让犯规方重打',ball_in_hand:'全台自由摆母球',choose_self:'选择自己先打',choose_opponent:'选择对手先打',claim_frame:'申请结束本局',offer_concession:'提出认输',accept_concession:'接受认输',decline_concession:'继续本局'};
let snapshot=null,recordKey=null,animation=null,playing=false,animTime=0,duration=0,localDirty=false,requestBusy=false,previewSignature=null,autoAt=0,toastTimer;
let followPreview=true;let selectedPocket=null;let scrubbing=false;let localFeasible=true;let firing=false;
let displayedAnnotation=null;
const annotationDrafts=new Map();
const scene=new TableScene($('viewport'),xy=>{if(!snapshot?.human_turn||snapshot.busy||playing||firing||layoutEditor.editing)return;const cue=snapshot.state.balls.find(b=>b.id==='cue');$('phi').value=((Math.atan2(xy[1]-cue.y,xy[0]-cue.x)*180/Math.PI+360)%360).toFixed(2);sync('phi');changed();},async(id,xy)=>{
 if(layoutEditor.editing)layoutEditor.select(id);
 try{if(!layoutInteractionBlocked())await command('move',{id,xy});}catch{}
 if(snapshot)scene.setBalls(snapshot.state);
});
const layoutInteractionBlocked=()=>!snapshot||requestBusy||snapshot.busy||playing||firing;
const layoutEditor=new LayoutEditor(command,()=>{syncLayoutInteraction();refreshAim();},layoutInteractionBlocked);
const landingRegion=new LandingRegionEditor(scene,layoutInteractionBlocked,()=>{if(snapshot)renderAnnotation(snapshot);});
function syncLayoutInteraction(){
 if(!snapshot)return;
 const editing=layoutEditor.editing;
 scene.setInteraction(snapshot.state,editing?null:snapshot.placement);
 scene.edit=editing||(snapshot.mode==='practice'&&$('edit').checked&&!snapshot.busy&&!playing);
 scene.onEditPoint=editing?(xy,id)=>layoutEditor.selectPoint(xy,id):null;
}
const shot=()=>{const s={phi_deg:+$('phi').value,cue_speed_mps:+$('speed').value,side:+$('a').value,top:+$('b').value,elevation_deg:+$('elevation').value,target_id:$('target').value||null,pocket_id:selectedPocket,intent:$('humanIntent').value};if(snapshot?.state.cue_in_hand){const cue=snapshot.state.balls.find(b=>b.id==='cue');s.cue_position=[cue.x,cue.y];}if(snapshot&&!snapshot.state.free_ball&&(snapshot.state.phase==='red'||snapshot.mode==='practice')){const hit=firstContact(snapshot.state,s,snapshot.physics.radius);if(hit&&(snapshot.mode==='practice'||snapshot.state.legal_ids?.includes(hit.id)||snapshot.on_ids?.includes(hit.id)))s.target_id=hit.id;}return s;};
scene.onPlace=async(xy,locked)=>{if(requestBusy||playing||snapshot?.busy||firing)return;try{await command('place',{xy,locked});localDirty=true;if(!locked){scene.floatingCue=snapshot.state.balls.find(b=>b.id==='cue')&&[snapshot.state.balls.find(b=>b.id==='cue').x,snapshot.state.balls.find(b=>b.id==='cue').y];}refreshAim();}catch{}};
scene.onRotate=delta=>{if(!snapshot?.human_turn||snapshot.busy||playing||firing||layoutEditor.editing)return;$('phi').value=((+$('phi').value+delta+360)%360).toFixed(2);sync('phi');changed();};
function waitingForPlacement(){return snapshot?.placement?.required&&!snapshot.placement.locked;}
function refreshAim(){
  if(!snapshot||playing||scrubbing)return;
  if(layoutEditor.editing){
    scene.cue(null,null,false);scene.aimGuides(null,null,false);updateButtons();return;
  }
  const s=snapshot.state,a=shot(),supported=safeCue(s,a,snapshot.table,snapshot.physics);localFeasible=!!supported;
  if(supported&&snapshot.human_turn&&!snapshot.busy){const adjusted=Math.abs(supported.elevation_deg-a.elevation_deg)>.01||Math.abs(supported.cue_speed_mps-a.cue_speed_mps)>.01;if(adjusted){$('elevation').value=supported.elevation_deg.toFixed(1);$('speed').value=supported.cue_speed_mps.toFixed(2);$('elevationRange').value=$('elevation').value;$('speedRange').value=$('speed').value;drawControls();$('cueStatus').textContent='已抬杆避让库边/后方球，并按仰角限制杆速';}else $('cueStatus').textContent='球杆已通过库边与球体间隙检查';}else if(!supported)$('cueStatus').textContent='架杆受阻：请提高击打点或调整方向';
  const show=!layoutEditor.editing&&!s.pending_choices.length&&s.phase!=='finished'&&!waitingForPlacement();scene.cue(s,a,show);scene.aimGuides(s,a,show&&snapshot.human_turn&&$('showGuide').checked);updateButtons();}
function updateButtons(){if(!snapshot)return;const editingBlocked=snapshot.busy||playing||firing;for(const id of ['phi','phiRange','a','b','elevation','elevationRange','speed','speedRange','target','centerSpin','humanIntent'])$(id).disabled=!!editingBlocked;for(const b of document.querySelectorAll('[data-mode]'))b.disabled=!!editingBlocked;const blocked=editingBlocked||layoutEditor.editing||snapshot.state.phase==='finished'||(snapshot.state.pending_choices.length&&!(!snapshot.human_turn&&snapshot.preview?.shot.decision))||waitingForPlacement();$('preview').disabled=!!blocked||!snapshot.human_turn||!localFeasible;$('fire').disabled=!!blocked||(snapshot.human_turn?!localFeasible:!snapshot.preview);$('fire').firstChild.textContent=localDirty||!snapshot.preview?'预演并出杆 ':'出杆 ';
  $('annotationTry').disabled=!!blocked||!localFeasible;
  $('annotationSave').disabled=!!snapshot.busy||requestBusy;
  for(const id of ['annotationBefore','annotationAfter','annotationContinue','annotationHistory','annotationNext','annotationImport'])$(id).disabled=!!snapshot.busy||requestBusy||firing;
}
async function fireCurrent(annotation=false){if(firing||requestBusy||!snapshot||playing||snapshot.busy||layoutEditor.editing)return;if(waitingForPlacement()){toast('请先在 D 区单击锁定母球位置');return;}if(snapshot.state.pending_choices.length&&(snapshot.human_turn||!snapshot.preview?.shot.decision)){toast('请先选择犯规后的裁判决定');return;}if(snapshot.human_turn&&!localFeasible){toast('当前球杆受阻，请调整击打点或方向');return;}firing=true;updateButtons();try{if(localDirty||!snapshot.preview||annotation&&snapshot.preview.source!=='manual_stroke_nominal_physics_preview'){await command('preview',snapshot.human_turn?{shot:shot()}:{});const deadline=performance.now()+120000;while(snapshot.busy||(!snapshot.preview&&snapshot.planning?.running)){if(performance.now()>deadline)throw Error('预演超时，请重试');await new Promise(r=>setTimeout(r,100));await poll();}if(snapshot.error||!snapshot.preview)throw Error(snapshot.error||'预演未成功，请调整击球参数');if(!annotation)await new Promise(r=>setTimeout(r,650));}await command(annotation?'annotate_try':'fire',annotation?{desired_cue_region:snapshot.annotation_selected?null:landingRegion.data()}:{noise:$('noise').checked});if(scene.aiming)scene.leaveAim();}catch(e){toast(e.message);}finally{firing=false;updateButtons();}}
window.addEventListener('keydown',e=>{if(['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)||document.querySelector('dialog[open]'))return;const key=e.key.toLowerCase();if(key==='w'){e.preventDefault();if(snapshot?.human_turn&&!layoutEditor.editing&&!waitingForPlacement()&&!playing&&!snapshot.busy)scene.enterAim(snapshot.state,shot());}else if(key==='s'){e.preventDefault();scene.leaveAim();}else if(e.code==='Space'){e.preventDefault();if(!e.repeat)fireCurrent();}});
function toast(message){$('toast').textContent=message;$('toast').style.display='block';clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').style.display='none',6000);}
async function command(action,data={}){if(['preview','recommendation'].includes(action))followPreview=true;if(requestBusy)throw Error('请等待当前操作');requestBusy=true;updateButtons();try{
const importing=action==='annotations/import';
const payload=importing?{body:data}:{headers:{'Content-Type':'application/json'},body:JSON.stringify(data)};
const response=await fetch('/api/'+action,{method:'POST',...payload}),body=await response.json();if(!response.ok)throw Error(body.error||'操作失败');if(action==='recommendation')previewSignature=null;
if(action.startsWith('layout_')||(action==='move'&&layoutEditor.active)){followPreview=true;localDirty=true;previewSignature=null;scrubbing=false;scene.paths(scene.idealGroup,{},0,true);}
if(importing||['annotate_checkout','annotate_continue'].includes(action)){
  playing=false;scrubbing=false;previewSignature=null;
  landingRegion.setMode(null);$('layoutEditMode').checked=false;
  if(importing||action==='annotate_checkout'){
    recordKey=null;localDirty=true;selectedPocket=null;scene.floatingCue=null;scene.setPaths({},{});$('previewDetails').hidden=true;
  }
}
if(importing){
  for(const row of body.annotation_history)if(row.imported)annotationDrafts.delete(row.id);
  displayedAnnotation=null;landingRegion.sync(body.table,null);
}
if(action==='new'){localDirty=true;previewSignature=null;selectedPocket=null;updateShot({phi_deg:90,cue_speed_mps:1.4,side:0,top:0,elevation_deg:0,target_id:null});$('previewDetails').hidden=true;}apply(body);if((importing||action==='annotate_checkout'&&data.view==='before')&&body.record&&!body.record.ideal.shot.decision){updateShot(body.record.ideal.shot);refreshAim();}if(action==='new'&&body.mode==='layout_lab')document.querySelector('[data-camera="top"]').click();return body;}catch(e){toast(e.message);throw e;}finally{requestBusy=false;updateButtons();}}
function sync(name){$(name+'Range').value=$(name).value;drawControls();if(snapshot)scene.cue(snapshot.state,shot(),!playing);}
function clampSpin(){const limit=snapshot?.physics.max_tip_offset??.65;let a=+$('a').value,b=+$('b').value,n=Math.hypot(a,b);if(n>limit){a*=limit/n;b*=limit/n;}$('a').value=a.toFixed(2);$('b').value=b.toFixed(2);if(Math.hypot(+$('a').value,+$('b').value)>limit){$('a').value=(a*.99).toFixed(2);$('b').value=(b*.99).toFixed(2);}}
function changed(){followPreview=false;scrubbing=false;localDirty=true;if(snapshot)scene.setBalls(snapshot.state);$('previewDetails').hidden=true;drawControls();scene.paths(scene.idealGroup,{},0,true);refreshAim();$('status').textContent=localFeasible?'参数已更新；可预演或按空格出杆':'架杆受阻，请调整方向或母球击打点';}
for(const name of ['phi','elevation','speed']){$(name).addEventListener('input',()=>{sync(name);changed();});$(name+'Range').addEventListener('input',()=>{$(name).value=name==='phi'?Number($(name+'Range').value).toFixed(2):$(name+'Range').value;changed();});}
for(const name of ['a','b'])$(name).addEventListener('input',()=>{clampSpin();changed();});$('centerSpin').onclick=()=>{$('a').value=$('b').value=0;changed();};$('humanIntent').onchange=()=>changed();$('target').onchange=()=>{selectedPocket=null;changed();renderAssessment(snapshot);};
function drawControls(){const c=$('spin'),ctx=c.getContext('2d'),n=c.width,m=n/2,R=n*.355,a=+$('a').value,b=+$('b').value;ctx.clearRect(0,0,n,n);ctx.strokeStyle='#58715d';ctx.lineWidth=1;ctx.setLineDash([3,7]);ctx.beginPath();ctx.moveTo(m,12);ctx.lineTo(m,n-12);ctx.moveTo(12,m);ctx.lineTo(n-12,m);ctx.stroke();ctx.setLineDash([]);const grad=ctx.createRadialGradient(m-R*.35,m-R*.45,R*.05,m,m,R);grad.addColorStop(0,'#fffef0');grad.addColorStop(.55,'#e3e7d4');grad.addColorStop(.86,'#b6c5ac');grad.addColorStop(1,'#728c78');ctx.shadowColor='#0007';ctx.shadowBlur=18;ctx.shadowOffsetY=10;ctx.fillStyle=grad;ctx.beginPath();ctx.arc(m,m,R,0,Math.PI*2);ctx.fill();ctx.shadowBlur=0;ctx.shadowOffsetY=0;ctx.strokeStyle='#78977977';ctx.setLineDash([3,5]);ctx.beginPath();ctx.arc(m,m,R*(snapshot?.physics.max_tip_offset??.65),0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);const x=m-a*R,y=m-b*R;ctx.strokeStyle='#845f2d';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,10,0,Math.PI*2);ctx.stroke();ctx.fillStyle='#ba7b2d';ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();ctx.font='17px Segoe UI,Microsoft YaHei';ctx.textAlign='center';ctx.fillStyle='#90a98e';ctx.fillText('高杆',m,22);ctx.fillText('低杆',m,n-10);ctx.fillText('左',15,m+5);ctx.fillText('右',n-15,m+5);
  $('spinName').textContent=(b>.04?'高杆':b<-.04?'低杆':'中杆')+' · '+(a>.04?'左塞':a<-.04?'右塞':'无侧旋');const e=$('elevationView'),g=e.getContext('2d'),w=e.width,h=e.height,angle=+$('elevation').value*Math.PI/180;g.clearRect(0,0,w,h);g.fillStyle='#243d30';g.fillRect(0,h-35,w,35);g.fillStyle='#789c7288';g.fillRect(0,h-36,w,2);const bx=w*.79,by=h-63,br=27;g.fillStyle='#e8e9d6';g.beginPath();g.arc(bx,by,br,0,Math.PI*2);g.fill();g.setLineDash([5,7]);g.strokeStyle='#6a8768';g.beginPath();g.moveTo(18,by);g.lineTo(bx,by);g.stroke();g.setLineDash([]);const tx=bx-br-6,ty=by;g.strokeStyle='#ccb184';g.lineWidth=8;g.lineCap='round';g.beginPath();g.moveTo(tx-400*Math.cos(angle),ty-400*Math.sin(angle));g.lineTo(tx,ty);g.stroke();g.strokeStyle='#80a4ab';g.lineWidth=9;g.beginPath();g.moveTo(tx-4*Math.cos(angle),ty-4*Math.sin(angle));g.lineTo(tx,ty);g.stroke();g.strokeStyle='#d0b169';g.lineWidth=1.5;g.beginPath();g.arc(tx,ty,105,Math.PI,Math.PI+angle);g.stroke();g.fillStyle='#bfa66f';g.font='21px Segoe UI';g.textAlign='left';g.fillText((+$('elevation').value).toFixed(1)+'°',tx-145,ty-12);g.fillStyle='#79917b';g.font='16px Segoe UI,Microsoft YaHei';g.fillText('水平桌面',15,h-10);
}
let spinDrag=false;$('spin').addEventListener('pointerdown',e=>{spinDrag=true;$('spin').setPointerCapture(e.pointerId);setSpin(e);});$('spin').addEventListener('pointermove',e=>{if(spinDrag)setSpin(e);});$('spin').addEventListener('pointerup',()=>spinDrag=false);function setSpin(e){const r=$('spin').getBoundingClientRect();$('a').value=-(e.clientX-r.left-r.width/2)/(r.width*.355);$('b').value=-(e.clientY-r.top-r.height/2)/(r.height*.355);clampSpin();changed();}
let elevationDrag=false;function setElevation(e){const r=$('elevationView').getBoundingClientRect(),x=(e.clientX-r.left)/r.width*660,y=(e.clientY-r.top)/r.height*200;const angle=Math.atan2(137-y,494-x)*180/Math.PI;$('elevation').value=Math.min(snapshot?.physics.max_elevation_deg??20,Math.max(0,angle)).toFixed(1);sync('elevation');changed();}$('elevationView').onpointerdown=e=>{elevationDrag=true;$('elevationView').setPointerCapture(e.pointerId);setElevation(e);};$('elevationView').onpointermove=e=>{if(elevationDrag)setElevation(e);};$('elevationView').onpointerup=()=>elevationDrag=false;
function updateShot(s){selectedPocket=s.pocket_id||null;
  const defensive=['safety','escape','multi_escape','contain','deny_snooker','breakoff'];
  $('humanIntent').value=s.intent==='snooker'?'snooker':defensive.includes(s.intent)?'safety':'attack';
  $('phi').value=s.phi_deg.toFixed(2);$('speed').value=s.cue_speed_mps.toFixed(2);$('a').value=s.side.toFixed(2);$('b').value=s.top.toFixed(2);$('elevation').value=s.elevation_deg.toFixed(1);if(s.target_id)$('target').value=s.target_id;for(const name of ['phi','speed','elevation'])$(name+'Range').value=$(name).value;drawControls();}
function apply(data){if(snapshot?.server_instance===data.server_instance&&data.status_serial<snapshot.status_serial)return;const previous=snapshot;snapshot=data;renderModel(data);if(!data.preview&&!data.record)$('previewDetails').hidden=true;if(!data.preview&&previous?.preview)previewSignature=null;if(!scene.table||scene.table.corner_pocket_radius!==data.table.corner_pocket_radius){scene.build(data.table,data.physics,data.geometry);for(const name of ['speed','elevation']){$(name).max=$(name+'Range').max=name==='speed'?data.physics.max_cue_speed:data.physics.max_elevation_deg;}$('maxElevation').textContent=data.physics.max_elevation_deg+'°';}
  const s=data.state;layoutEditor.render(data);syncLayoutInteraction();for(let i=0;i<2;i++){$('score'+i).textContent=s.scores[i];$('player'+i).classList.toggle('active',s.player===i);}$('label0').textContent=data.mode==='ai_ai'?aiModelLabel(data,0):data.mode==='layout_lab'?'选手 1':data.mode==='practice'?'练习者':'你';$('label1').textContent=data.mode==='ai_ai'?aiModelLabel(data,1):data.mode==='layout_lab'?'选手 2':data.mode==='practice'?'自由练习':'AI 对手';if(data.mode==='ai_ai')for(let i=0;i<2;i++)$('label'+i).title=modelDescription(data.ai_models?.[i]?.model_info);$('phase').textContent=phaseNames[s.phase]||s.phase;$('shotNumber').textContent='第 '+(s.stroke+1)+' 杆';$('turnBadge').textContent=s.phase==='finished'?'本局结束':layoutEditor.active?'选手 '+(s.player+1)+' 击球':data.human_turn?'你的回合':data.mode==='ai_ai'?'AI '+String(s.player+1).padStart(2,'0')+' 回合':'AI 回合';$('tableInfo').textContent=`标准球桌 · ${s.balls.filter(b=>b.colour==='red').length} 颗红球 · 台面 ${data.score_context.available} 分`+(s.free_ball?' · 自由球':'');
  for(const b of document.querySelectorAll('[data-mode]'))b.classList.toggle('active',b.dataset.mode===data.mode);$('editLabel').hidden=data.mode!=='practice';$('autoplayLabel').hidden=layoutEditor.active;
  const ids=data.targets||[],current=$('target').value,key=ids.join(',')+s.free_ball;if($('target').dataset.key!==key){$('target').innerHTML='';for(const id of ids){const ball=s.balls.find(b=>b.id===id);const o=document.createElement('option');o.value=id;o.textContent=(s.free_ball&&!data.on_ids?.includes(id)?'提名 / ':'')+(cn[ball?.colour]||id)+(ball?.colour==='red'?' '+id.replace('red_',''):'');$('target').append(o);}if(ids.includes(current))$('target').value=current;$('target').dataset.key=key;}
  $('target').previousElementSibling.textContent=s.free_ball?'自由球提名（可选非活球作为活球）':'提名彩球';const automatic=data.human_turn&&!s.free_ball&&(s.phase==='red'||data.mode==='practice');$('target').hidden=automatic;$('target').previousElementSibling.hidden=automatic;$('targetHelp').hidden=!automatic;$('placementHint').hidden=layoutEditor.editing||!data.placement?.required;$('placementHint').textContent=data.placement?.locked?'母球已锁定 · 再次点击母球可重新摆放':'在 D 区移动鼠标摆放母球，左键单击锁定';
  if(data.preview&&(followPreview||!localDirty)&&previous?.preview!==data.preview){const sig=JSON.stringify(data.preview.shot)+data.revision;if(previewSignature!==sig){previewSignature=sig;localDirty=false;autoAt=performance.now()+1600;scrubbing=false;updateShot(data.preview.shot);if(data.preview.execution?.manual_adjustment)toast('已自动调整球杆仰角/杆速，完整参数已同步到右侧');const p=data.preview.nominal;scene.setPaths(Object.keys(p.trajectories_3d||{}).length?p.trajectories_3d:p.trajectories,null);$('previewDetails').hidden=false;$('previewDetails').textContent='';const b=document.createElement('b');b.textContent=p.foul_points?'预计犯规 '+p.foul_points+' 分':'理想结果 · 得分 '+(p.points||0);$('previewDetails').append(b,document.createElement('br'),document.createTextNode('母球落点 '+(p.cue_destination_m?p.cue_destination_m.map(v=>v.toFixed(3)).join(', ')+' m':'落袋 / 无落点')));}}
  const rk=data.record?(data.record.annotation_id||data.record.number+':'+data.record.actual.seed):null;
  if(rk&&rk!==recordKey){
    recordKey=rk;animation=data.record;duration=Math.max(.01,animation.actual.outcome.duration);
    if(!animation.annotation_id)renderStrokeLabels($('lastShotLabels'),animation.actual.shot_metrics);
    if(scene.aiming)scene.leaveAim();
    scrubbing=false;
    playing=!animation.annotation_id||animation.annotation_autoplay;
    animTime=playing?-.75:data.annotation_selected?.view==='after'?duration:0;
    $('replay').disabled=!!animation.actual.executed_shot?.decision;
    $('scrub').disabled=$('replay').disabled||!Object.keys(animation.actual.outcome.trajectories||{}).length;
    updateReplayClock(Math.max(0,animTime));
    if(animation.annotation_id){
      localDirty=true;previewSignature=null;scene.floatingCue=null;$('previewDetails').hidden=true;
    }
    if(playing)showReplayPaths();
    $('replayTitle').textContent=animation.annotation_id?'标注试杆 '+animation.number+' · 路径回放':'第 '+animation.number+' 杆 · 路径对照';
    $('replayDetail').textContent=animation.actual.foul_points?'犯规 +'+animation.actual.foul_points+' 分：'+animation.actual.foul_reasons.join('、'):'本杆得分 '+animation.actual.points+' · '+(animation.actual.noise_enabled?'含模拟误差':'无执行误差');
  }
  renderAnnotation(data);
  if(!data.record&&previous?.record){renderStrokeLabels($('lastShotLabels'),null);animation=null;recordKey=null;playing=false;scrubbing=false;duration=0;animTime=0;$('replayTitle').textContent='等待第一杆';$('replayDetail').textContent='规划后出杆，逐杆对照两条路径';$('timeLabel').textContent='0.0 / 0.0 s';$('scrub').value=0;scene.setPaths(nominalPaths(data.preview),{});$('scrub').disabled=$('replay').disabled=true;}
  if(!playing&&!scrubbing&&!scene.dragId)scene.setBalls(data.preview?.input_state||s);if(!scrubbing)scene.cue(data.preview?.input_state||s,shot(),!layoutEditor.editing&&!playing&&s.phase!=='finished'&&!s.pending_choices.length);
  renderMatch(data);renderPlanning(data);
  refreshAim();updateButtons();$('aiSuggest').disabled=data.busy||data.planning?.running||data.planning?.warming_up||playing||s.phase==='finished'||(layoutEditor.active&&data.layout_editor?.can_plan===false);$('aiSuggest').textContent=layoutEditor.active?'开始 AI 分析（无时限）':'让 AI 推荐击球方案';$('status').textContent=data.error?data.error:data.busy?'正在计算出杆结果…':data.planning?.running?(data.preview?'已找到 '+data.recommendations.length+(layoutEditor.active?' 个方案，可选择查看或停止分析':' 个方案，后台继续补充，可随时出杆'):'正在寻找首个可执行方案…'):playing?'正在回放实际击球':s.pending_choices.length?'请先选择犯规后的处理方式':s.phase==='finished'?'本局结束，开始下一局':layoutEditor.editing?(data.layout_editor?.plan_error||'拖动球或添加目标球，再开始 AI 分析'):waitingForPlacement()?'请在 D 区移动并单击锁定母球':!localFeasible?'架杆受阻：请调整击打点或方向':data.preview&&!localDirty?'理想路径已显示，可以出杆':data.human_turn?'鼠标瞄准 · W 俯身 · A/D 微调 · 空格出杆':'点击 AI 推荐，或打开自动进行';
  renderRecommendations(data);
  $('decisions').hidden=!s.pending_choices.length||data.busy||playing;if(s.pending_choices.length){$('decisions').replaceChildren(document.createTextNode(s.free_ball?'自由球已判定 · 请选择接杆方式':'裁判决定 · 请选择后续处理'));for(const d of s.pending_choices){const b=document.createElement('button');b.textContent=decisions[d]||d;b.onclick=()=>command('decision',{decision:d}).catch(()=>{});$('decisions').append(b);}}
  renderAssessment(data);if(data.error&&data.error!==previous?.error)toast(data.error);if(!$('settingsDialog').open)fillModelEditors();
  if(data.revision!==previous?.revision)autoAt=performance.now()+1200;
}
function position(path,t){if(!path?.length)return null;let lo=0,hi=path.length-1;while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(path[mid][0]<=t)lo=mid;else hi=mid-1;}const a=path[lo],b=path[Math.min(lo+1,path.length-1)],f=b[0]>a[0]?Math.max(0,Math.min(1,(t-a[0])/(b[0]-a[0]))):0;return a.slice(1).map((v,i)=>v+(b[i+1]-v)*f);}
function showReplayPaths(){
  scene.aimGuides(null,null,false);
  scene.setPaths(nominalPaths(animation.ideal),{});
}
function nominalPaths(plan){
  const nominal=plan?.nominal;
  return Object.keys(nominal?.trajectories_3d||{}).length?nominal.trajectories_3d:nominal?.trajectories||{};
}
function updateReplayClock(t){$('scrub').value=t/duration*1000;$('timeLabel').textContent=`${t.toFixed(1)} / ${duration.toFixed(1)} s`;}
function renderReplay(){if(!animation)return;const t=Math.min(duration,Math.max(0,animTime)),out=animation.actual.outcome,xyz=out.trajectories_3d||{},pos={},potted=new Set();for(const [id,path] of Object.entries(out.trajectories))pos[id]=position(xyz[id]?.length?xyz[id]:path,t);for(const e of out.events)if(['ball_pocket','ball_off_table'].includes(e.type)&&e.time<=t)potted.add(e.ids[0]);if(animation.annotation_id&&t>=duration)scene.setBalls(animation.actual.next_state);else scene.setBalls(animation.before,pos,potted);
  const paths={};for(const [id,path] of Object.entries(Object.keys(xyz).length?xyz:out.trajectories)){paths[id]=path.filter(p=>p[0]<=t);const p=position(path,t);if(p)paths[id].push([t,...p]);}scene.paths(scene.actualGroup,paths,0xf1ab6f,false);
  scene.cue(animation.before,animation.actual.executed_shot,animTime<.09);if(animTime<0){const a=animation.actual.executed_shot.phi_deg*Math.PI/180,offset=animTime<-.13?.04+.07*Math.sin((animTime+.75)/.62*Math.PI):Math.max(0,-animTime)*.5;scene.cueGroup.position.copy(scene.direction(-Math.cos(a)*offset,-Math.sin(a)*offset));}else scene.cueGroup.position.set(0,0,0);
  updateReplayClock(t);
}
scene.tick=dt=>{
 scene.idealGroup.visible=$('showIdeal').checked;scene.actualGroup.visible=$('showActual').checked;
 if(playing&&animation){animTime+=dt*+$('playSpeed').value;renderReplay();if(animTime>=duration+.4){playing=false;scene.cueGroup.position.set(0,0,0);if(animation.annotation_id)scene.setPaths(nominalPaths(snapshot.preview),{});scene.setBalls(snapshot.state);scene.cue(snapshot.state,shot(),snapshot.state.phase!=='finished');autoAt=performance.now()+1600;apply(snapshot);}}
 if(!snapshot||layoutEditor.active||$('settingsDialog').open||!$('autoplay').checked||snapshot.human_turn||snapshot.busy||snapshot.planning?.running||snapshot.planning?.warming_up||playing||requestBusy||firing||performance.now()<=autoAt)return;
 if(snapshot.state.phase==='finished'){if(snapshot.match?.next_frame_available){autoAt=performance.now()+3000;command('next_frame').catch(()=>{});}return;}
 autoAt=performance.now()+3000;
 if(snapshot.preview&&!localDirty&&snapshot.preferred_recommendation!=null){
  if(snapshot.preferred_recommendation!=null&&snapshot.preferred_recommendation!==snapshot.selected_recommendation){command('recommendation',{index:snapshot.preferred_recommendation}).catch(()=>{});return;}
  command('fire',{noise:$('noise').checked,automatic:true}).catch(()=>{});
 }else if(['completed','deadline','error'].includes(snapshot.planning?.phase)&&snapshot.preferred_recommendation==null){$('autoplay').checked=false;toast('本轮未找到通过自动出杆检查的方案；可增加思考时间或手动检查路线');}
 else command('preview',{automatic:true}).catch(()=>{});
};
$('preview').onclick=()=>command('preview',{shot:shot()}).catch(()=>{});$('aiSuggest').onclick=()=>command('preview',{}).catch(()=>{});$('fire').onclick=()=>fireCurrent();
$('replay').onclick=async()=>{
  if(!animation||requestBusy||snapshot?.busy||firing)return;
  try{
    if(animation.annotation_id){
      const id=animation.annotation_id;
      await command('annotate_checkout',{attempt_id:id,view:'after',prepare_replay:true});
      const deadline=performance.now()+120000;
      while(snapshot.busy&&snapshot.annotation_selected?.id===id){
        if(performance.now()>deadline)throw Error('生成回放超时');
        await new Promise(r=>setTimeout(r,150));
        await poll();
      }
      if(snapshot.annotation_selected?.id!==id)return;
      if(snapshot.error)throw Error(snapshot.error);
      animation=snapshot.record;
      $('scrub').disabled=!Object.keys(animation.actual.outcome.trajectories||{}).length;
      if($('scrub').disabled)return;
    }
    scrubbing=false;animTime=-.75;playing=true;showReplayPaths();updateButtons();
  }catch(error){toast(error.message);}
};
$('scrub').oninput=()=>{scrubbing=true;playing=false;animTime=+$('scrub').value/1000*duration;scene.aimGuides(null,null,false);renderReplay();};$('edit').onchange=syncLayoutInteraction;$('showGuide').onchange=refreshAim;$('brightness').oninput=()=>{scene.setBrightness(+$('brightness').value);$('brightnessValue').textContent=Math.round(+$('brightness').value*100)+'%';};

function annotationHistoryLabel(row){
  if(row.supplement_for)return `第 ${row.supplement_for.position} 球形 · 人工补充 ${row.supplement_index}`;
  const candidate=row.candidate;
  return candidate?`第 ${candidate.position} 球形 · 候选 ${candidate.index}/${candidate.count}${candidate.advanced?' · 主线':''}`
    : `试杆 ${row.number}`;
}

function renderAnnotationHistory(data, selected){
  const history=data.annotation_history||[], select=$('annotationHistory');
  $('annotationHistoryPanel').hidden=!history.length;
  $('annotationContinue').hidden=!selected;
  $('annotationExportWorking').hidden=!data.annotation_imported_count;
  $('annotationNext').hidden=!history.some(row=>row.imported&&row.rating===null&&row.id!==selected?.id);
  const key=JSON.stringify(history), current=select.value, active=selected?.id||'';
  if(select.dataset.history!==key){
    const nodes=document.createDocumentFragment(), groups=new Map();
    for(const row of history){
      const score=row.rating===null?'待评分':`${row.rating} 分`;
      const option=new Option(`${annotationHistoryLabel(row)} · ${score}`,row.id);
      const positionInfo=row.candidate||row.supplement_for;
      if(positionInfo){
        const {frame_id,position}=positionInfo, groupKey=frame_id+'/'+position;
        if(!groups.has(groupKey)){
          const group=document.createElement('optgroup');
          group.label=`球形 ${position} · ${row.scores.join('–')}`;
          groups.set(groupKey,group);nodes.append(group);
        }
        groups.get(groupKey).append(option);
      }else{
        nodes.append(option);
      }
    }
    select.replaceChildren(nodes);
    select.dataset.history=key;
    if(history.some(row=>row.id===current)) select.value=current;
  }
  if(select.dataset.active!==active){
    if(active) select.value=active;
    select.dataset.active=active;
  }
  $('annotationView').textContent=selected
    ? `${annotationHistoryLabel(selected)} · ${selected.decision?'裁判选择':selected.view==='after'?'杆后分析，可瞄准、预演或搜索':'杆前，可评分或重试'}`
    : '当前球形可开始新的标注，历史杆法仍可调回。';
}

function initAnnotationOptions(options){
  if(!options||$('annotationManualResults').childElementCount)return;
  for(const [kind,title] of Object.entries(options.manual_results)){
    const label=document.createElement('label'),select=document.createElement('select');
    select.name=kind;
    select.append(new Option('未标注',''),new Option('成功','success'),new Option('失败','failure'));
    label.append(kind.replace('_',' ')+' · '+title,select);
    $('annotationManualResults').append(label);
  }
  const failureTags=new Set(options.failure_tags);
  for(const [tag,title] of Object.entries(options.note_tags)){
    const label=document.createElement('label'),box=document.createElement('input');
    box.type='checkbox';box.value=tag;
    label.append(box,title);
    $(failureTags.has(tag)?'annotationFailureTags':'annotationSuccessTags').append(label);
  }
}

function annotationFeedback(){
  return {
    note:$('annotationNote').value,
    note_tags:Array.from($('annotationNoteTags').querySelectorAll('input:checked'),box=>box.value),
    manual_results:Object.fromEntries(Array.from($('annotationManualResults').querySelectorAll('select'))
      .filter(select=>select.value).map(select=>[select.name,select.value])),
    desired_cue_region:landingRegion.data(),
  };
}

function renderAnnotationFeedback(){
  const {note_tags,manual_results}=annotationFeedback();
  $('annotationNoteCount').textContent=note_tags.length?`已选 ${note_tags.length} 项`:'';
  if(displayedAnnotation){
    const labels=Object.entries(manual_results).map(([kind,result])=>({
      kind:kind.replace('_',' '),success:result==='success',
    }));
    renderStrokeLabels($('lastShotLabels'),{labels});
  }
}
$('annotationManualResults').onchange=$('annotationNoteTags').onchange=renderAnnotationFeedback;

function renderAnnotation(data){
  const active=data.mode==='layout_lab', selected=active?data.annotation_selected:null, id=selected?.id||null;
  initAnnotationOptions(data.annotation_options);
  let draft;
  if(id!==displayedAnnotation){
    if(displayedAnnotation){
      annotationDrafts.set(displayedAnnotation,{rating:$('annotationRating').value,...annotationFeedback()});
    }
    draft=annotationDrafts.get(id)||(selected?.label||{desired_cue_region:selected?.initial_region});
    $('annotationRating').value=draft.rating??'';
    $('annotationNote').value=draft.note||'';
    for(const box of $('annotationNoteTags').querySelectorAll('input'))box.checked=draft.note_tags?.includes(box.value)??false;
    for(const select of $('annotationManualResults').querySelectorAll('select'))select.value=draft.manual_results?.[select.name]??'';
    displayedAnnotation=id;
    renderAnnotationFeedback();
  }
  const state=data.state;
  const context=id?`annotation:${id}`:active?JSON.stringify([data.server_instance,state.balls,state.scores,state.phase,state.player,state.cue_in_hand]):null;
  landingRegion.sync(data.table,context,draft?.desired_cue_region);
  $('annotationPanel').hidden=!active;
  $('annotationForm').hidden=!id;
  if(!active)return;
  renderAnnotationHistory(data,selected);
  $('annotationTry').textContent=selected?.view==='after'?'试下一杆并回放':'试杆并回放';
  if(id){
    const stop=selected.cue_stop;
    const inRegion=landingRegion.hasRegion?(landingRegion.includes(stop)?' · 落在期望范围内':' · 未落入期望范围'):'';
    $('annotationResult').textContent=`${annotationHistoryLabel(selected)} · ${selected.decision?decisions[selected.decision]||selected.decision:selected.foul_points?'犯规 '+selected.foul_points+' 分':'得分 '+selected.points} · 母球${stop?'停在 '+stop.map(x=>x.toFixed(3)).join(', ')+' m':'落袋或离台'} · 碰库 ${selected.cue_cushion_count} 次${inRegion}`;
  }
  const imported=(data.annotation_history||[]).filter(row=>row.imported&&!row.supplement_for);
  const rated=imported.filter(row=>row.rating!==null).length;
  $('annotationStatus').textContent=(data.annotation_imported_count
    ? `导入文件已评 ${rated} / ${imported.length} 杆`
    : `已保存 ${data.annotation_count||0} 杆`)+(id&&data.annotation_saved===id?' · 本杆已保存':'')
    +(data.legacy_annotation_table?' · 旧球谱沿用旧底袋参数':'');
}
$('annotationTry').onclick=()=>{
  if(layoutEditor.editing){toast('请先取消勾选「编辑球位」');return;}
  landingRegion.setMode(null);
  fireCurrent(true);
};
$('annotationSave').onclick=async()=>{
  const id=snapshot?.annotation_selected?.id,rating=$('annotationRating');
  if(!id)return;
  if(rating.value===''||!rating.reportValidity()){toast('请填写 0–100 的整数评分');return;}
  try{await command('annotate_save',{attempt_id:id,rating:Number(rating.value),...annotationFeedback()});}catch{}
};
for(const [button,view] of [['annotationBefore','before'],['annotationAfter','after']]){
  $(button).onclick=()=>command('annotate_checkout',{attempt_id:$('annotationHistory').value,view}).catch(()=>{});
}
$('annotationContinue').onclick=()=>command('annotate_continue').catch(()=>{});
$('annotationImport').onclick=()=>$('annotationFile').click();
$('annotationFile').onchange=async event=>{
  const file=event.target.files[0];event.target.value='';
  if(file)try{await command('annotations/import',file);}catch{}
};
$('annotationNext').onclick=()=>{
  const rows=snapshot?.annotation_history||[], id=snapshot?.annotation_selected?.id;
  const at=rows.findIndex(row=>row.id===id), next=[...rows.slice(at+1),...rows.slice(0,at)]
    .find(row=>row.imported&&row.rating===null);
  if(next)command('annotate_checkout',{attempt_id:next.id,view:'before'}).catch(()=>{});
};
$('layoutImport').onclick=()=>$('layoutFile').click();
$('layoutFile').onchange=async e=>{
  const file=e.target.files[0];e.target.value='';if(!file)return;
  try{
    const content=JSON.parse(await file.text()),state=content.state||content.before||content;
    if(!Array.isArray(state.balls))throw Error('请选择包含单个球形的状态 JSON');
    await command('layout_import',{state});
  }catch(error){toast(error.message);}
};
for(const b of document.querySelectorAll('[data-camera]'))b.onclick=()=>{for(const x of document.querySelectorAll('[data-camera]'))x.classList.toggle('active',x===b);scene.cameraPreset(b.dataset.camera,snapshot?.state,shot());};$('resetCamera').onclick=()=>document.querySelector('[data-camera="broadcast"]').click();$('fullscreen').onclick=()=>{if(document.fullscreenElement)document.exitFullscreen();else document.querySelector('.arena').requestFullscreen();};
$('settings').onclick=()=>{fillModelEditors();$('firstBreaker').value=snapshot.match?.first_breaker??0;$('bestOf').value=snapshot.match?.best_of??1;updateMatchFormat();$('directedSafety').checked=!!snapshot?.directed_safety;fillPlanningSettings();$('settingsDialog').showModal();};$('newGame').onclick=async()=>{try{const best=Number($('bestOf').value);if(!Number.isInteger(best)||best<1||best>35||best%2!==1)throw Error('比赛最多局数请填写 1—35 的奇数');await command('new',{mode:snapshot.mode,layout:$('layout').value,first_breaker:+$('firstBreaker').value,best_of:best});$('settingsDialog').close();}catch{}};for(const b of document.querySelectorAll('[data-mode]'))b.onclick=async()=>{if(b.dataset.mode===snapshot?.mode)return;try{await command('new',{mode:b.dataset.mode,layout:$('layout').value});}catch{}};
$('save').onclick=async()=>{const data=await(await fetch('/api/save')).json(),a=document.createElement('a'),url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.href=url;a.download='snooker-game-'+new Date().toISOString().replaceAll(':','-')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
let polling=false;async function poll(){if(polling||requestBusy)return;polling=true;try{const r=await fetch('/api/status'),body=await r.json();if(!r.ok)throw Error(body.error||'游戏服务不可用');apply(body);}catch(e){$('status').textContent='连接游戏服务失败：'+e.message;}finally{polling=false;}}drawControls();async function schedulePoll(){await poll();setTimeout(schedulePoll,snapshot?.planning?.running?200:700);}schedulePoll();
// Exposed read-only inspection surface for repeatable interface verification.
window.snookerView={get state(){return snapshot;},get scene(){return scene;},get shot(){return shot();},get playing(){return playing;},get landingRegion(){return landingRegion.data();}};

function defenseHints(defense){
 if(!defense)return [];
 const grades={high_quality:'高质量防守',containing:'限制进攻',attack_left:'留下进攻机会'};
 const labels=[grades[defense.defense_grade]];
 if(defense.opponent_snookered)labels.push('形成规则斯诺克');
 if(defense.physical_reply?.scoring===true)labels.push('仿真找到对手得分路线');
 return labels.filter(Boolean);
}

function renderAssessment(data){
 const plan=data?.preview||data?.record?.ideal,report=plan?.tactical_decision;
 const panel=$('difficultyPanel');panel.hidden=!report?.per_ball_per_pocket;if(panel.hidden)return;
 const rows=report.per_ball_per_pocket.filter(r=>r.target_id===$('target').value),key=String(data.revision)+':'+$('target').value+':'+selectedPocket;
 if($('pocketGrid').dataset.key===key)return;$('pocketGrid').dataset.key=key;$('pocketGrid').replaceChildren();
 const names={lb:'开球端左袋',rb:'开球端右袋',lc:'左中袋',rc:'右中袋',lt:'顶端左袋',rt:'顶端右袋'};
 for(const id of ['lt','rt','lc','rc','lb','rb']){const row=rows.find(r=>r.pocket_id===id);if(!row)continue;const b=document.createElement('button');b.classList.toggle('selected',selectedPocket===id);b.textContent=names[id]+' · '+(row.direct_route_available?Math.round((1-row.success_prior)*100)+'/100':'无直线路线');b.title='模型难度，数值越小越容易。点击设置几何瞄准方向，再预演。';b.onclick=()=>{if(!data.human_turn||data.busy||playing)return;selectedPocket=id;const target=data.state.balls.find(r=>r.id===$('target').value),cue=data.state.balls.find(r=>r.id==='cue'),pocket=data.geometry.pockets.find(r=>r.id===id);if(!target||!pocket)return;const aim=row.aim_point_m||pocket.center,dx=aim[0]-target.x,dy=aim[1]-target.y,n=Math.hypot(dx,dy),gx=target.x-2*data.physics.radius*dx/n,gy=target.y-2*data.physics.radius*dy/n;$('phi').value=((Math.atan2(gy-cue.y,gx-cue.x)*180/Math.PI+360)%360).toFixed(2);sync('phi');changed();renderAssessment(data);};$('pocketGrid').append(b);}
 const t=report.selected||{},parts=[report.reason,...defenseHints(report.selected?.defense)];if(t.effective_scoring_estimate!=null)parts.push('扰动下进球估计 '+Math.round(t.effective_scoring_estimate*100)+'%');if(t.pot_and_easy_next_rate!=null)parts.push('进球且下一杆较容易 '+Math.round(t.pot_and_easy_next_rate*100)+'%');if(t.defense){const d=t.defense;if(Number.isFinite(d.opponent_nearest_on_distance_m))parts.push('对手最近活球 '+d.opponent_nearest_on_distance_m.toFixed(2)+' m');if(d.cue_in_baulk)parts.push('理想落点回到开球区');if(Number.isFinite(d.cue_rail_gap_m)&&d.cue_rail_gap_m<.05)parts.push('母球距库 '+Math.round(d.cue_rail_gap_m*1000)+' mm');}$('tacticReason').textContent=parts.filter(Boolean).join(' · ');
}

function renderPlanning(data){
 const p=data.planning||{},visible=p.warming_up||p.running||p.phase&&p.phase!=='idle';
 $('planningStatus').hidden=!visible;
 if(!visible)return;
 $('planningTitle').textContent=p.warming_up?'物理引擎首次预热中':p.running?(data.recommendations.length?'已有 '+data.recommendations.length+' 个方案 · 继续补充':'正在寻找可执行方案'):(p.phase==='deadline'?'已到思考时限':'本轮规划已停止');
 const names={fast:'快速',standard:'标准',deep:'深度'},elapsed=(p.elapsed_seconds||0).toFixed(1),first=p.first_option_seconds;
 const budget=p.unlimited?'已用 '+elapsed+' 秒 · 无时限':elapsed+' / '+(p.total_seconds??data.planning_settings?.total_seconds??15)+' 秒';
 $('planningText').textContent=p.warming_up?'正在准备物理计算，可先观察、瞄准和摆放母球。':(names[p.profile]||'')+' · '+budget+(first!=null?' · 首个方案 '+first.toFixed(1)+' 秒':'')+'。'+(p.message||'')+(p.first_target_missed?' 当前局面尚未找到合法路线，将继续检查。':'');
 $('stopPlanning').hidden=!p.running;$('stopPlanning').disabled=requestBusy;
}
function renderRecommendations(data){
 const options=data.recommendations||[],host=$('recommendations'),firstOptions=host.children.length===0;host.hidden=!options.length;
 const key=JSON.stringify(options)+':'+data.selected_recommendation;if(host.dataset.key===key)return;host.dataset.key=key;
 for(const node of [...host.children])if(!options.some(o=>String(o.index)===node.dataset.index))node.remove();
 for(const o of options){
  let b=[...host.children].find(node=>node.dataset.index===String(o.index));
  if(!b){b=document.createElement('button');b.dataset.index=String(o.index);host.append(b);}
  b.className='recommendation'+(o.index===data.selected_recommendation?' selected':'');
  const intent=o.points?'进攻':'防守 / 解球',target=data.state.balls.find(v=>v.id===o.shot.target_id),rate=o.scoring_rate;
  b.textContent=(o.index+1)+'. '+(o.stage_label||'方案')+' · '+intent+' · '+(cn[target?.colour]||o.shot.target_id||'裁判选择')+(o.shot.pocket_id?' → '+({lb:'开球端左袋',rb:'开球端右袋',lc:'左中袋',rc:'右中袋',lt:'顶端左袋',rt:'顶端右袋'}[o.shot.pocket_id]||o.shot.pocket_id):'')+' · '+o.shot.cue_speed_mps.toFixed(2)+' m/s'+(rate!=null&&o.points?' · 仿真得分 '+Math.round(rate*100)+'%':'')+(o.preferred?' · 建议优先':'');
  const spins=[];if(Math.abs(o.shot.top)>.01)spins.push(o.shot.top>0?'高杆':'低杆');if(Math.abs(o.shot.side)>.01)spins.push(o.shot.side>0?'左塞':'右塞');if(spins.length)b.textContent+=' · '+spins.join(' / ');
  const next=o.next_position?.options?.[0];if(o.points&&next){const ball=data.state.balls.find(v=>v.id===next.target_id);b.textContent+=' · 下一杆 '+(cn[ball?.colour]||next.target_id)+' '+next.cue_distance_m.toFixed(2)+' m / '+next.cut_angle_deg.toFixed(0)+'°';}
  if(o.automatic_eligible===false){const pending=o.automatic_rejection_reasons?.every(r=>r==='awaiting_execution_checks');b.textContent+=pending?' · 待复核':' · 仅供预演';b.title=pending?'正在复核执行误差，尚未用于自动出杆':'该方案未通过自动出杆筛选，AI 不会自动采用';}
  const defense=defenseHints(o.defense);
  if(!o.points&&defense.length)b.textContent+=' · '+defense.join(' · ');
  b.onclick=()=>{if(!playing&&!snapshot.busy&&!firing)command('recommendation',{index:o.index,shot:o.shot}).catch(()=>{});};
 }
 if(options.length&&firstOptions)host.scrollIntoView({block:'end',behavior:'smooth'});
}
function fillPlanningSettings(){const s=snapshot?.planning_settings||{profile:'standard',first_seconds:3,total_seconds:15,phased:true};$('planningProfile').value=s.profile;$('firstPlanSeconds').value=s.first_seconds;$('totalPlanSeconds').value=s.total_seconds;$('phasedPlanning').checked=s.phased;$('planningSettingsStatus').textContent='保存后用于下一次 AI 推荐。';}
$('savePlanningSettings').onclick=async()=>{try{await command('planning_settings',{profile:$('planningProfile').value,first_seconds:+$('firstPlanSeconds').value,total_seconds:+$('totalPlanSeconds').value,phased:$('phasedPlanning').checked});$('planningSettingsStatus').textContent='已保存，下次推荐生效。';}catch(e){$('planningSettingsStatus').textContent=e.message;}};
$('stopPlanning').onclick=()=>command('stop_planning').catch(()=>{});

// Keep the editable model draft separate from the 700 ms server status polling.
function modelBusy(busy){const ids=['applyModel','chooseModel','clearModel','modelPath','newGame','firstBreaker','bestOf','directedSafety','planningProfile','firstPlanSeconds','totalPlanSeconds','phasedPlanning','savePlanningSettings',...[0,1].flatMap(p=>['applyModel','chooseModel','clearModel','modelPath'].map(id=>id+p))];for(const id of ids)$(id).disabled=busy;}
$('settingsDialog').addEventListener('cancel',e=>{if(requestBusy)e.preventDefault();});
$('phi').addEventListener('change',()=>{const value=Number($('phi').value);if(Number.isFinite(value)){$('phi').value=(((value%360)+360)%360).toFixed(2);sync('phi');changed();}});
function modelSlot(player){return player===null?(snapshot?.single_model||{checkpoint:snapshot?.checkpoint,model_info:snapshot?.model_info}):(snapshot?.ai_models?.[player]||{});}
function fillModelEditors(){const dual=snapshot?.mode==='ai_ai';$('singleModelSettings').hidden=dual;$('aiModelSettings').hidden=!dual;$('settingsDialog').classList.toggle('dual-model-mode',dual);for(const player of [null,0,1]){const suffix=player===null?'':player,slot=modelSlot(player);$('modelPath'+suffix).value=slot.checkpoint||'';$('modelPath'+suffix).title=slot.checkpoint||'';$('modelStatus'+suffix).textContent=modelDescription(slot.model_info,player!==null);$('modelStatus'+suffix).title=modelDescription(slot.model_info);}}
function aiModelLabel(data,player){const info=data.ai_models?.[player]?.model_info;return 'AI '+String(player+1).padStart(2,'0')+(info?.loaded?' · '+(info.algorithm==='candidate_double_q'?'Q':'PPO')+' #'+info.update:' · 物理搜索');}
function setupModelPicker(player){
 const suffix=player===null?'':player,path=$('modelPath'+suffix),status=$('modelStatus'+suffix),fileInput=$('modelFile'+suffix),applyButton=$('applyModel'+suffix);
 $('clearModel'+suffix).onclick=()=>{path.value='';status.textContent='点击“'+applyButton.textContent+'”切换为物理搜索';};
 $('chooseModel'+suffix).onclick=()=>fileInput.click();
 applyButton.onclick=async()=>{modelBusy(true);status.textContent='正在检查并载入模型…';try{const data={path:path.value};if(player!==null)data.player=player;await command('model',data);const slot=modelSlot(player);path.value=slot.checkpoint||'';path.title=slot.checkpoint||'';status.textContent=modelDescription(slot.model_info,player!==null);status.title=modelDescription(slot.model_info);if(player===null)$('settingsDialog').close();toast((player===null?'AI':'AI '+String(player+1).padStart(2,'0'))+(slot.model_info?.loaded?' 已载入模型 · update '+slot.model_info.update:' 已切换为物理搜索'));}catch(e){status.textContent=e.message;}finally{modelBusy(false);}};
 fileInput.onchange=async()=>{const file=fileInput.files[0];if(!file)return;if(requestBusy){status.textContent='请等待当前操作完成';return;}requestBusy=true;modelBusy(true);status.textContent='正在导入并检查 '+file.name+'…';try{if(!/\.(pt|pth)$/i.test(file.name)||file.size>256*1024*1024)throw Error('请选择不超过 256 MB 的 .pt / .pth 检查点');const response=await fetch('/api/model-upload',{method:'POST',headers:{'Content-Type':'application/octet-stream','X-Model-Filename':encodeURIComponent(file.name)},body:file}),body=await response.json();if(!response.ok)throw Error(body.error||'模型导入失败');path.value=body.path;status.textContent='已导入 '+file.name+'，点击“'+applyButton.textContent+'”生效';}catch(e){status.textContent=e.message;}finally{requestBusy=false;modelBusy(false);fileInput.value='';}};
}
for(const player of [null,0,1])setupModelPicker(player);

function modelDescription(info,compact=false){return info?.loaded?'已载入 update '+info.update+' · '+(info.algorithm==='candidate_double_q'?'Double Q':'PPO')+' · '+info.device+' · SHA256 '+info.sha256.slice(0,12)+(compact?'':' · '+info.path):'当前使用物理搜索';}
function renderModel(data){
 const info=data.model_info,plan=data.preview,used=plan?.policy_identity,usage=plan?.model_usage;
 const label=$('activeModel');
 if(!info?.loaded){label.textContent=(data.mode==='ai_ai'?'AI '+String(data.state.player+1).padStart(2,'0')+' · ':'')+'物理搜索 · 未选择模型';label.title='请选择检查点并点击应用模型';return;}
 const confirmed=used?.sha256===info.sha256&&used?.path===info.path&&(data.mode!=='ai_ai'||plan?.model_player===data.state.player);
 label.textContent=(data.mode==='ai_ai'?'AI '+String(data.state.player+1).padStart(2,'0')+' · ':'')+'模型已载入 · update '+info.update+' · '+(confirmed?(usage?.actor_rank_calls?'本杆已调用 '+(info.algorithm==='candidate_double_q'?'Double Q':'PPO')+' · '+(usage.selected_is_actor_first?'采用网络首选':'物理复核后选杆'):usage?.critic_calls?'本杆模型估值已参与':'本杆由物理与规则搜索决策'):plan?'等待当前方 AI 规划':'等待下一杆 AI 规划');
 label.title=modelDescription(info)+' · 推理进程 '+info.worker_pid;
}

$('directedSafety').onchange=async()=>{const enabled=$('directedSafety').checked;try{await command('search',{directed_safety:enabled});toast(enabled?'已启用防守搜索试验，下一杆重新规划':'已恢复默认防守搜索');}catch{$('directedSafety').checked=!!snapshot?.directed_safety;}};

function updateMatchFormat(){const n=Number($('bestOf').value);$('matchFormatHelp').textContent=Number.isInteger(n)&&n>=1&&n<=35&&n%2===1?`${n}局${(n+1)/2}胜；后续每局轮换开球。更改后点击“开始新比赛”生效。`:'请填写 1—35 之间的奇数，例如 3局2胜、5局3胜。';}
$('bestOf').addEventListener('input',updateMatchFormat);
$('nextFrame').onclick=()=>command('next_frame').catch(()=>{});
$('viewZoom').oninput=()=>{const value=+$('viewZoom').value;scene.setViewZoom(value/100);$('viewZoomValue').textContent=value+'%';};
function winPercent(p,finished){return !finished&&p>.999?'>99.9%':!finished&&p<.001?'<0.1%':(p*100).toFixed(1)+'%';}
function renderMatch(data){
 const s=data.state,m=data.match||{frame_number:1,best_of:1,target_wins:1,frame_scores:[0,0]},estimate=data.win_estimate;
 const names=data.mode==='ai_ai'?[aiModelLabel(data,0),aiModelLabel(data,1)]:data.mode==='layout_lab'?['选手 1','选手 2']:data.mode==='practice'?['练习者 1','练习者 2']:['你','AI 对手'];
 $('frameCaption').textContent=`第 ${m.frame_number} 局 · ${m.best_of}局${m.target_wins}胜`;$('matchScore').textContent=m.frame_scores.join(' : ');
 for(let p=0;p<2;p++){const active=s.phase!=='finished'&&s.player===p&&s.break_points>0;const element=$('break'+p);element.hidden=!active;element.textContent='BREAK '+s.break_points;$('winName'+p).textContent=names[p];}
 $('humanIntentField').hidden=!data.human_turn;$('dimensionNote').textContent=`台面 ${(data.table.length*1000).toFixed(0)} × ${(data.table.width*1000).toFixed(0)} mm · 球径 ${(data.physics.radius*2000).toFixed(1)} mm。缩放同时放大台面与球。`;
 if(estimate?.frame_probabilities){const probabilities=estimate.frame_probabilities;for(let p=0;p<2;p++){$('winValue'+p).textContent=winPercent(probabilities[p],s.phase==='finished');$('winFill'+p).style.width=(probabilities[p]*100)+'%';}
  $('winScope').textContent=s.phase==='finished'?'本局结束':'本局胜率 · 估算';$('winBar').setAttribute('aria-label',names.map((n,p)=>n+' '+(probabilities[p]*100).toFixed(1)+'%').join('，'));
  $('winBar').title=`本局估算：${names[0]} ${(estimate.frame_probabilities[0]*100).toFixed(1)}%；${names[1]} ${(estimate.frame_probabilities[1]*100).toFixed(1)}%。`;
  $('winExplanation').textContent=`本局分差 ${s.scores[0]-s.scores[1]} 分；台面剩余 ${estimate.remaining_points} 分。当前方${estimate.board.unresolved?'尚待裁判选择':estimate.board.snookered?'处于斯诺克':estimate.board.cue_in_hand?'可在 D 区摆放母球':'可用直线机会已纳入估算'}。本局估算 ${(estimate.frame_probabilities[0]*100).toFixed(1)}% : ${(estimate.frame_probabilities[1]*100).toFixed(1)}%。`;
  const fmt=v=>v==null?'—':(v*100).toFixed(1)+'%';const statKey=JSON.stringify([names,estimate.statistics]);if($('matchStatistics').dataset.key!==statKey){$('matchStatistics').dataset.key=statKey;$('matchStatistics').replaceChildren();for(let p=0;p<2;p++){const box=document.createElement('div');box.className='match-stat-card';const title=document.createElement('b');title.textContent=names[p];box.append(title);const r=estimate.statistics[p];for(const [name,value] of [['进攻进球',`${r.attack_pots}/${r.attack_strokes} · ${fmt(r.pot_success_rate)}`],['安全球成功',`${r.safety_successes}/${r.defensive_strokes} · ${fmt(r.safety_success_rate)}`],['防守后下一杆被得分',`${r.defensive_replies_scored}/${r.defensive_reply_count}`],['斯诺克',`${r.snooker_successes}/${r.defensive_strokes}`],['长台进球',`${r.long_pot_successes}/${r.long_pot_attempts}`],['犯规',`${r.fouls}/${r.physical_strokes}`],['最高单杆',r.max_break],['平均上手得分',r.mean_completed_visit==null?'—':r.mean_completed_visit.toFixed(2)]]){const row=document.createElement('div');const label=document.createElement('span');label.textContent=name;const v=document.createElement('span');v.textContent=value;row.append(label,v);box.append(row);}$('matchStatistics').append(box);}}
 }
 const show=s.phase==='finished'&&!playing;$('frameResult').hidden=!show;if(show){$('resultEyebrow').textContent=m.finished?'MATCH COMPLETE · 整场结束':'FRAME COMPLETE · 本局结束';$('frameResultText').textContent=(m.finished?names[m.winner]:names[s.winner]||'双方')+(m.finished?' 赢得比赛':' 赢得本局');$('frameResultDetail').textContent=`本局 ${s.scores.join(' : ')} · 总局分 ${m.frame_scores.join(' : ')} · ${m.best_of}局${m.target_wins}胜`;$('nextFrame').hidden=!m.next_frame_available;$('nextFrame').disabled=data.busy||requestBusy;}
}
