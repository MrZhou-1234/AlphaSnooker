// Fast geometric guides. The server's physical preview remains authoritative.
const dot=(a,b)=>a.reduce((n,v,i)=>n+v*b[i],0),length=a=>Math.sqrt(dot(a,a));
export function firstContact(state,shot,radius){
  const cue=state.balls.find(b=>b.id==='cue'),origin=shot.cue_position||[cue.x,cue.y],a=shot.phi_deg*Math.PI/180,d=[Math.cos(a),Math.sin(a)];let best=null;
  for(const b of state.balls){if(b.id==='cue')continue;const v=[b.x-origin[0],b.y-origin[1]],along=dot(v,d),p2=dot(v,v)-along*along;if(along<=0||p2>4*radius*radius)continue;const t=along-Math.sqrt(Math.max(0,4*radius*radius-p2));if(t>=-1e-7&&(!best||t<best.distance))best={id:b.id,ball:b,distance:Math.max(0,t),point:[origin[0]+d[0]*Math.max(0,t),origin[1]+d[1]*Math.max(0,t)]};}
  return best;
}
export function cueAxis(state,shot,p){
  const a=shot.phi_deg*Math.PI/180,e=shot.elevation_deg*Math.PI/180,back=[-Math.cos(e)*Math.cos(a),-Math.cos(e)*Math.sin(a),Math.sin(e)],left=[-Math.sin(a),Math.cos(a),0],up=[Math.sin(e)*Math.cos(a),Math.sin(e)*Math.sin(a),Math.cos(e)],ball=state.balls.find(b=>b.id==='cue'),xy=shot.cue_position||[ball.x,ball.y],depth=Math.sqrt(Math.max(0,1-shot.side**2-shot.top**2));
  return {back,tip:[xy[0],xy[1],p.radius].map((v,i)=>v+p.radius*(depth*back[i]+shot.side*left[i]+shot.top*up[i]))};
}
export function cueClearance(state,shot,t,p){
  const {tip,back}=cueAxis(state,shot,p),sweep=p.cue_length+p.cue_backstroke,taper=(p.cue_butt_radius-p.cue_shaft_radius)/p.cue_length,shaft=s=>p.cue_shaft_radius+taper*Math.min(s,p.cue_length),clip=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));let gap=1,obstacle=null;const check=(v,name)=>{if(v<gap){gap=v;obstacle=name;}};
  for(const b of state.balls){if(b.id==='cue')continue;const v=[b.x-tip[0],b.y-tip[1],p.radius-tip[2]],proj=dot(v,back),perp=Math.sqrt(Math.max(0,dot(v,v)-proj*proj));for(const s of [clip(proj+taper*perp/Math.sqrt(1-taper*taper),0,p.cue_length),clip(proj,p.cue_length,sweep)])check(length(v.map((v,i)=>v-s*back[i]))-p.radius-shaft(s),'ball:'+b.id);}
  const cloth=[0,p.cue_length,sweep];for(const [c,boundary,out,name] of [[0,0,-1,'left_rail'],[0,t.width,1,'right_rail'],[1,0,-1,'bottom_rail'],[1,t.length,1,'top_rail']]){if(out*back[c]<=1e-10)continue;const cross=(boundary-tip[c])/back[c];cloth.push(clip(cross,0,sweep));const lo=cross-shaft(Math.max(0,cross))/Math.abs(back[c]),hi=cross+(t.rail_top_width+p.cue_butt_radius)/Math.abs(back[c]);if(lo>sweep||hi<0)continue;for(const s of [Math.max(0,lo),Math.min(sweep,hi),clip(p.cue_length,Math.max(0,lo),Math.min(sweep,hi))])check(tip[2]+s*back[2]-shaft(s)-t.cushion_height,name);}
  for(const s of cloth){const point=tip.map((v,i)=>v+s*back[i]);if(point[0]>=0&&point[0]<=t.width&&point[1]>=0&&point[1]<=t.length)check(point[2]-shaft(s),'cloth');}return {gap,obstacle};
}
export function safeCue(state,shot,t,p){
  if(!state?.balls?.length)return null;let fixed={...shot};if(fixed.elevation_deg>5)fixed.cue_speed_mps=Math.min(fixed.cue_speed_mps,p.max_elevated_cue_speed);
  if(cueClearance(state,fixed,t,p).gap>=p.cue_clearance-1e-9)return fixed;
  for(let e=Math.max(.5,shot.elevation_deg);e<=p.max_elevation_deg+1e-8;e+=.5){fixed={...shot,elevation_deg:e,cue_speed_mps:e>5?Math.min(shot.cue_speed_mps,p.max_elevated_cue_speed):shot.cue_speed_mps};if(cueClearance(state,fixed,t,p).gap>=p.cue_clearance-1e-9)return fixed;}return null;
}
export function validPlacement(xy,state,t,p){
  if(!xy?.every(Number.isFinite)||xy[0]<p.radius||xy[0]>t.width-p.radius||xy[1]<p.radius||xy[1]>t.length-p.radius)return false;
  if(state.hand_area==='d'&&(xy[1]>t.baulk_y+1e-9||Math.hypot(xy[0]-t.width/2,xy[1]-t.baulk_y)>t.d_radius+1e-9))return false;
  return state.balls.every(b=>b.id==='cue'||Math.hypot(xy[0]-b.x,xy[1]-b.y)>=2*p.radius+1e-6);
}
export function guides(state,shot,t,p){
  const cue=state.balls.find(b=>b.id==='cue'),origin=shot.cue_position||[cue.x,cue.y],a=shot.phi_deg*Math.PI/180,d=[Math.cos(a),Math.sin(a)],hit=firstContact(state,shot,p.radius);
  function end(start,dir,max=5){let n=max;for(const [v,s,lo,hi] of [[dir[0],start[0],p.radius,t.width-p.radius],[dir[1],start[1],p.radius,t.length-p.radius]])if(Math.abs(v)>1e-9)n=Math.min(n,Math.max(0,((v>0?hi:lo)-s)/v));return [start[0]+n*dir[0],start[1]+n*dir[1]];}
  const result={incoming:[origin,hit?hit.point:end(origin,d)],hit,branches:[]};if(hit){const normal=[(hit.ball.x-hit.point[0])/(2*p.radius),(hit.ball.y-hit.point[1])/(2*p.radius)],v=dot(d,normal),tangent=[d[0]-normal[0]*v,d[1]-normal[1]*v],speed=length(tangent);result.branches.push({kind:'target',points:[[hit.ball.x,hit.ball.y],end([hit.ball.x,hit.ball.y],normal,.75)]});if(speed>.02)result.branches.push({kind:'cue',points:[hit.point,end(hit.point,tangent.map(v=>v/speed),.7)]});}return result;
}
