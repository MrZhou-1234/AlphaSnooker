import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {safeCue,cueAxis,guides,validPlacement} from './aiming.js';
import {tablePoint,tableDirection,tableFromWorld} from './view_coordinates.js';

const colours={white:0xf4f1df,red:0xa51322,yellow:0xe5b41c,green:0x078745,brown:0x774122,blue:0x176bcc,pink:0xec7f9d,black:0x101316};
export class TableScene {
  constructor(host,onAim,onMove) {
    this.host=host;this.onAim=onAim;this.onMove=onMove;this.balls=new Map();
    this.renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});this.renderer.setPixelRatio(Math.min(devicePixelRatio,2));
    this.renderer.shadowMap.enabled=true;this.renderer.shadowMap.type=THREE.PCFSoftShadowMap;
    this.renderer.toneMapping=THREE.ACESFilmicToneMapping;this.renderer.toneMappingExposure=1.15;
    host.appendChild(this.renderer.domElement);this.scene=new THREE.Scene();this.scene.background=new THREE.Color('#151c18');this.scene.fog=new THREE.FogExp2('#161d19',.05);
    this.perspective=new THREE.PerspectiveCamera(43,1,.02,40);this.ortho=new THREE.OrthographicCamera(-2,2,2,-2,.02,40);this.camera=this.perspective;this.controls=new OrbitControls(this.camera,this.renderer.domElement);
    this.controls.target.set(0,.1,0);this.controls.enableDamping=true;this.controls.minDistance=1.05;this.controls.maxDistance=7;this.controls.maxPolarAngle=Math.PI*.49;
    this.controls.mouseButtons={LEFT:null,MIDDLE:THREE.MOUSE.DOLLY,RIGHT:THREE.MOUSE.ROTATE};this.controls.enablePan=false;
    this.scene.add(new THREE.HemisphereLight(0xe8f3e4,0x29231a,1.0));this.scene.add(new THREE.AmbientLight(0xc7dbce,.45));
    this.tableGroup=new THREE.Group();this.scene.add(this.tableGroup);this.ballGroup=new THREE.Group();this.scene.add(this.ballGroup);
    this.idealGroup=new THREE.Group();this.actualGroup=new THREE.Group();this.scene.add(this.idealGroup,this.actualGroup);this.cueGroup=new THREE.Group();this.scene.add(this.cueGroup);this.guideGroup=new THREE.Group();this.scene.add(this.guideGroup);this.placement={enabled:false,locked:true};this.aiming=false;
    this.room();this.cameraPreset('broadcast');new ResizeObserver(()=>this.resize()).observe(host);this.resize();this.bind();
    this.keys=new Set();this.walkAngle=-Math.PI/2;this.walkYaw=0;this.walkLook=null;this.crouch=false;
    window.addEventListener('keydown',e=>{if(['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)||document.querySelector('dialog[open]'))return;if(['a','d','x'].includes(e.key.toLowerCase())){e.preventDefault();if(e.key.toLowerCase()==='x'&&!e.repeat){if(this.view!=='walk')this.cameraPreset('walk');this.crouch=!this.crouch;this.walkUpdate();}else if(e.key.toLowerCase()!=='x'){if(!this.aiming&&this.view!=='walk')this.cameraPreset('walk');this.keys.add(e.key.toLowerCase());}}});window.addEventListener('keyup',e=>this.keys.delete(e.key.toLowerCase()));window.addEventListener('blur',()=>this.keys.clear());
    this.lastTime=performance.now();this.tick=null;this.renderer.setAnimationLoop(()=>{const now=performance.now(),dt=Math.min(.1,(now-this.lastTime)/1000);if(this.keys.has('a')||this.keys.has('d')){const sign=(this.keys.has('d')?1:0)-(this.keys.has('a')?1:0);if(this.aiming)this.onRotate?.(-sign*dt*(this.keys.has('shift')?1:6));else if(this.view==='walk'){this.walkAngle+=sign*dt*.65;this.walkUpdate();}}this.tick?.(dt);this.lastTime=now;this.controls.update();this.renderer.render(this.scene,this.camera);});
  }
  material(colour,roughness=.5,metalness=0){return new THREE.MeshStandardMaterial({color:colour,roughness,metalness});}
  box(group,w,h,d,x,y,z,material){const m=new THREE.Mesh(new THREE.BoxGeometry(w,h,d),material);m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;group.add(m);return m;}
  cylinder(group,r1,r2,height,x,y,z,material,segments=48){const m=new THREE.Mesh(new THREE.CylinderGeometry(r1,r2,height,segments),material);m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;group.add(m);return m;}
  texture(type){const c=document.createElement('canvas');c.width=c.height=512;const ctx=c.getContext('2d');const img=ctx.createImageData(512,512);let seed=819;const rand=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
    for(let y=0;y<512;y++)for(let x=0;x<512;x++){const i=4*(x+y*512);let v=rand();if(type==='wood'){const grain=Math.sin(y*.11+Math.sin(x*.009)*2)+.5*Math.sin(y*.4+x*.002);img.data[i]=76+grain*8+v*10;img.data[i+1]=43+grain*5+v*7;img.data[i+2]=26+grain*3+v*5;}else{const weave=((x+y)%2)*2;img.data[i]=120+v*28+weave;img.data[i+1]=120+v*28+weave;img.data[i+2]=120+v*28+weave;}img.data[i+3]=255;}ctx.putImageData(img,0,0);const t=new THREE.CanvasTexture(c);t.wrapS=t.wrapT=THREE.RepeatWrapping;t.repeat.set(type==='wood'?3:14,type==='wood'?1:28);t.anisotropy=this.renderer.capabilities.getMaxAnisotropy();t.colorSpace=THREE.SRGBColorSpace;return t;}
  room(){const room=new THREE.Group();room.rotation.y=Math.PI;this.scene.add(room);this.overhead=[];const floorMat=this.material(0x333027,.87);floorMat.map=this.texture('wood');floorMat.map.repeat.set(8,8);this.box(room,13,.12,15,0,-.9,0,floorMat);
    const wall=this.material(0x28332d,.95),wood=this.material(0x1d2824,.7);this.box(room,13,5,.14,0,1.5,4.5,wall);this.box(room,.14,5,12,-4.5,1.5,0,wall);this.box(room,.14,5,12,4.5,1.5,0,wall);
    this.box(room,13,1.2,.18,0,-.25,4.39,wood);for(let x=-6;x<=6;x+=.7)this.box(room,.035,1.25,.03,x,-.23,4.28,this.material(0x4d4b35));
    for(const x of [-2.8,2.8]){const frame=this.material(0x605339,.5,.3);this.box(room,1.2,.9,.07,x,1.6,4.34,frame);this.box(room,1.08,.78,.08,x,1.6,4.29,this.material(0x112c23));const light=new THREE.PointLight(0xffc584,11,4,2);light.position.set(x,1.65,3.8);room.add(light);}
    const seat=this.material(0x25372c,.92),oak=this.material(0x443526,.6);for(const x of [-1,0,1]){this.box(room,.5,.12,.48,x,-.38,3.7,seat);this.box(room,.5,.65,.1,x,-.08,3.94,seat);for(const dx of [-.18,.18])for(const dz of [-.17,.17])this.box(room,.045,.4,.045,x+dx,-.65,3.7+dz,oak);}
    this.box(room,.8,.3,2.5,3.6,-.35,.3,seat);this.box(room,.17,.65,2.6,3.96,-.15,.3,seat);for(const z of [-.9,.3,1.5])this.box(room,.7,.12,.74,3.55,-.15,z,seat);
    for(const z of [-.85,.85]){this.overhead.push(this.box(room,.93,.09,.5,0,2.15,z,this.material(0x141a18,.45,.5)));const lightMat=new THREE.MeshBasicMaterial({color:0xffe9bd});this.overhead.push(this.box(room,.83,.007,.41,0,2.10,z,lightMat));this.overhead.push(this.cylinder(room,.01,.01,1.3,0,2.84,z,this.material(0x4e5147,.5,.6),12));
      const spot=new THREE.SpotLight(0xfff1da,12,12,1.08,.85,1.2);spot.position.set(0,2.08,z);spot.target.position.set(0,0,z*.6);spot.castShadow=true;spot.shadow.mapSize.set(2048,2048);spot.shadow.bias=-.00008;spot.shadow.normalBias=.002;room.add(spot,spot.target);}
    const fill=new THREE.DirectionalLight(0xd3e7dc,.9);fill.position.set(-2,3,-2);room.add(fill);this.scene.traverse(o=>{if(o.isLight)o.userData.baseIntensity=o.intensity;});this.brightness=1;
  }
  world(x,y,z=0){return new THREE.Vector3(...tablePoint(this.table,x,y,z));}
  direction(x,y,z=0){return new THREE.Vector3(...tableDirection(x,y,z));}
  build(table,physics,geometry){this.table=table;this.physics=physics;this.geometry=geometry;this.tableGroup.clear();const g=this.tableGroup,w=table.width,l=table.length,r=physics.radius;
    const wood=new THREE.MeshPhysicalMaterial({map:this.texture('wood'),roughness:.65,clearcoat:.08,clearcoatRoughness:.6});const dark=this.material(0x171d18,.4,.25),gold=this.material(0xc0a56a,.35,.55),felt=this.material(0x075025,.91);felt.map=this.texture('felt');felt.map.repeat.set(9,18);
    const rounded=(width,depth,radius)=>{const sh=new THREE.Shape(),x=-width/2,y=-depth/2;sh.moveTo(x+radius,y);sh.lineTo(x+width-radius,y);sh.quadraticCurveTo(x+width,y,x+width,y+radius);sh.lineTo(x+width,y+depth-radius);sh.quadraticCurveTo(x+width,y+depth,x+width-radius,y+depth);sh.lineTo(x+radius,y+depth);sh.quadraticCurveTo(x,y+depth,x,y+depth-radius);sh.lineTo(x,y+radius);sh.quadraticCurveTo(x,y,x+radius,y);return sh;};
    const cabinet=new THREE.Mesh(new THREE.ExtrudeGeometry(rounded(w+.28,l+.28,.105),{depth:.36,bevelEnabled:true,bevelSize:.018,bevelThickness:.016,bevelSegments:4,steps:1}),wood);cabinet.rotation.x=-Math.PI/2;cabinet.position.y=-.46;cabinet.castShadow=true;cabinet.receiveShadow=true;g.add(cabinet);
    const surface=geometry.surfaces;
    const flatMesh=(triangles,height,material,name)=>{const vertices=[],uv=[];for(const tri of triangles)for(const v of tri){const p=this.world(...v,height);vertices.push(p.x,p.y,p.z);uv.push(v[0]/w,v[1]/l);}const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.computeVertexNormals();const mat=material.clone();mat.side=THREE.DoubleSide;const mesh=new THREE.Mesh(geo,mat);mesh.name=name;mesh.receiveShadow=true;g.add(mesh);return mesh;};
    const apronShape=rounded(w+.28,l+.28,.105),apronHole=rounded(w+.25,l+.25,.09);apronShape.holes.push(new THREE.Path(apronHole.getPoints(64)));const apron=new THREE.Mesh(new THREE.ExtrudeGeometry(apronShape,{depth:.13,bevelEnabled:false}),wood);apron.rotation.x=-Math.PI/2;apron.position.y=table.cushion_height-.133;apron.receiveShadow=true;g.add(apron);
    flatMesh(surface.deck,table.cushion_height-.003,wood,'continuous-rounded-rail-deck');
    flatMesh(surface.cloth,.001,felt,'continuous-pocket-slate');
    const cushion=this.material(0x09612c,.88);
    for(const rail of surface.cushions){flatMesh(rail.triangles,table.cushion_height,cushion,'continuous-cushion-top');const vertices=[];for(const [a,b] of rail.faces){const points=[this.world(...a,.001),this.world(...b,.001),this.world(...b,table.cushion_height),this.world(...a,table.cushion_height)];for(const i of [0,1,2,0,2,3])vertices.push(points[i].x,points[i].y,points[i].z);}const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));geo.computeVertexNormals();const mat=cushion.clone();mat.side=THREE.DoubleSide;const face=new THREE.Mesh(geo,mat);face.name='continuous-cushion-face';face.castShadow=true;face.receiveShadow=true;g.add(face);}
    const leather=this.material(0x514332,.98,0);
    for(const plate of surface.leather)flatMesh(plate.triangles,table.cushion_height+.0003,leather,plate.id==='lc'||plate.id==='rc'?'recessed-side-pocket-leather':'rounded-corner-pocket-leather');
    for(const pocket of surface.pockets){const vertices=[],outline=pocket.outline;const height=i=>i<pocket.entry_count?0:table.cushion_height-.003;
      for(let i=0;i<outline.length;i++){const a=outline[i],b=outline[(i+1)%outline.length];const points=[this.world(...a,-.075),this.world(...b,-.075),this.world(...b,height((i+1)%outline.length)),this.world(...a,height(i))];for(const j of [0,1,2,0,2,3])vertices.push(points[j].x,points[j].y,points[j].z);}
      const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));geo.computeVertexNormals();const throat=new THREE.Mesh(geo,new THREE.MeshStandardMaterial({color:0x050605,roughness:1,side:THREE.DoubleSide}));throat.name='recessed-pocket-throat';g.add(throat);
      const shape=new THREE.Shape(outline.map(p=>new THREE.Vector2(p[0]-w/2,p[1]-l/2)));const bottom=new THREE.Mesh(new THREE.ShapeGeometry(shape),new THREE.MeshBasicMaterial({color:0x020403,side:THREE.DoubleSide}));bottom.rotation.x=-Math.PI/2;bottom.position.y=-.074;bottom.name='pocket-bottom';g.add(bottom);
      if (pocket.id === 'lc' || pocket.id === 'rc') {
        // Mark the actual rear edge of the recessed leather without widening the opening.
        const rear = [...outline.slice(pocket.entry_count - 1), outline[0]];
        const points = rear.map(([x, y]) => this.world(x, y, table.cushion_height + .001));
        const lip = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(points),
          new THREE.LineBasicMaterial({color: 0x817157})
        );
        lip.name = 'middle-pocket-leather-edge';
        g.add(lip);
      }
    }
    for(const x of [-w*.4,w*.4])for(const z of [-l*.35,l*.35]){this.cylinder(g,.075,.11,.57,x,-.61,z,wood);this.cylinder(g,.115,.115,.035,x,-.865,z,gold);}
    const lineMaterial=new THREE.LineBasicMaterial({color:0xa2b39a,transparent:true,opacity:.32});const baulk=[this.world(0,table.baulk_y,.002),this.world(w,table.baulk_y,.002)];g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(baulk),lineMaterial));const arc=[];for(let i=0;i<=96;i++){const a=Math.PI+i*Math.PI/96;arc.push(this.world(w/2+table.d_radius*Math.cos(a),table.baulk_y+table.d_radius*Math.sin(a),.002));}g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(arc),lineMaterial));for(const [x,y] of [[w/2,table.baulk_y],[w/2,l/2],[w/2,l*.75],[w/2,l-.324]]){const p=this.world(x,y);this.cylinder(g,.002,.002,.001,p.x,.003,p.z,this.material(0xbbc2a3),12);}
    this.ballGeo=new THREE.SphereGeometry(r,32,24);this.ballMats={};for(const [c,v] of Object.entries(colours))this.ballMats[c]=new THREE.MeshPhysicalMaterial({color:v,roughness:.14,metalness:0,clearcoat:1,clearcoatRoughness:.08});
  }
  setBalls(state,positions=null,pocketed=new Set()){if(!this.table)return;const ids=new Set(state.balls.map(b=>b.id));for(const [id,obj] of this.balls)if(!ids.has(id)){this.ballGroup.remove(obj);this.balls.delete(id);}for(const b of state.balls){let ball=this.balls.get(b.id);if(!ball){ball=new THREE.Mesh(this.ballGeo,this.ballMats[b.colour]);ball.castShadow=true;ball.receiveShadow=true;ball.userData.ballId=b.id;this.ballGroup.add(ball);this.balls.set(b.id,ball);}const p=b.id==='cue'&&this.placement.enabled&&!this.placement.locked&&this.floatingCue?this.floatingCue:positions?.[b.id]||[b.x,b.y];const radius=this.physics.radius*(this.physics.per_ball?.find(v=>v.id===b.id)?.radius_scale||1);ball.position.copy(this.world(p[0],p[1],p[2]??radius+.0008));ball.scale.setScalar(radius/this.physics.radius);ball.visible=!pocketed.has(b.id);}}
  clearOwned(group){for(const child of group.children){child.geometry?.dispose();for(const material of (Array.isArray(child.material)?child.material:[child.material]))material?.dispose();}group.clear();}
  paths(group,paths,colour,dashed){this.clearOwned(group);if(!paths)return;for(const [id,path] of Object.entries(paths)){if(path.length<2)continue;const points=path.map(p=>this.world(p[1],p[2],p.length>3?p[3]+.002:.009+(id==='cue'?.002:0)));const mat=dashed?new THREE.LineDashedMaterial({color:colour,dashSize:.045,gapSize:.026,transparent:true,opacity:id==='cue'?.95:.62}):new THREE.LineBasicMaterial({color:colour,transparent:true,opacity:id==='cue'?.9:.6});const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),mat);line.computeLineDistances();group.add(line);}}
  setPaths(ideal,actual){this.paths(this.idealGroup,ideal,0x7bdef4,true);this.paths(this.actualGroup,actual,0xf1ab6f,false);}
  setBrightness(value){this.brightness=Math.max(.35,Math.min(2,value));this.scene.traverse(o=>{if(o.isLight&&o.userData.baseIntensity!=null)o.intensity=o.userData.baseIntensity*this.brightness;});}
  setInteraction(state,placement){this.inputState=state;this.placement={enabled:!!placement?.required,locked:!!placement?.locked};if(!this.placement.enabled||this.placement.locked)this.floatingCue=null;}
  aimGuides(state,shot,visible=true){this.clearOwned(this.guideGroup);if(!state?.balls?.length||!this.table||!visible)return;const data=guides(state,shot,this.table,this.physics);this.guideData=data;
    const pair=(points,colour)=>{const [a,b]=points,dx=b[0]-a[0],dy=b[1]-a[1],n=Math.hypot(dx,dy);if(n<1e-5)return;for(const sign of [-1,1]){const offset=[-dy/n*this.physics.radius*sign,dx/n*this.physics.radius*sign],ps=[a,b].map(p=>this.world(p[0]+offset[0],p[1]+offset[1],.004));this.guideGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(ps),new THREE.LineBasicMaterial({color:colour,transparent:true,opacity:.62})));}};
    pair(data.incoming,0xf2f3d7);for(const branch of data.branches)pair(branch.points,branch.kind==='cue'?0x88d4d7:0xd5bb7b);
    if(data.hit){const circle=[];for(let i=0;i<=64;i++)circle.push(this.world(data.hit.point[0]+this.physics.radius*Math.cos(i/64*Math.PI*2),data.hit.point[1]+this.physics.radius*Math.sin(i/64*Math.PI*2),.004));this.guideGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(circle),new THREE.LineBasicMaterial({color:0xf2f3d7,transparent:true,opacity:.8})));}}
  cue(state,shot,visible=true){this.clearOwned(this.cueGroup);if(!state?.balls?.length||!this.table||!visible)return;
    const supported=safeCue(state,shot,this.table,this.physics);this.cueSupported=!!supported;if(!supported)return;this.displayShot=supported;
    const {tip,back}=cueAxis(state,supported,this.physics),tipPosition=this.world(tip[0],tip[1],tip[2]),axis=this.direction(-back[0],-back[1],-back[2]);tipPosition.addScaledVector(axis,-.012);
    const len=this.physics.cue_length,shaft=new THREE.Mesh(new THREE.CylinderGeometry(this.physics.cue_shaft_radius,this.physics.cue_butt_radius,len,24),this.material(0xc6a578,.4));shaft.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),axis);shaft.position.copy(tipPosition).addScaledVector(axis,-len/2);shaft.castShadow=true;this.cueGroup.add(shaft);const tipMesh=new THREE.Mesh(new THREE.CylinderGeometry(this.physics.cue_shaft_radius,this.physics.cue_shaft_radius,.008,20),this.material(0x477f8b,.7));tipMesh.quaternion.copy(shaft.quaternion);tipMesh.position.copy(tipPosition);this.cueGroup.add(tipMesh);
    if(this.aiming)this.aimCamera(state,supported);
  }
  aimCamera(state,shot){const cue=state.balls.find(b=>b.id==='cue'),xy=shot.cue_position||[cue.x,cue.y],p=this.world(...xy),a=shot.phi_deg*Math.PI/180,forward=this.direction(Math.cos(a),Math.sin(a));this.camera.position.set(p.x-forward.x*1.25,.22,p.z-forward.z*1.25);this.controls.target.set(p.x+forward.x*1.2,.035,p.z+forward.z*1.2);this.controls.update();}
  enterAim(state,shot){this.aiming=true;this.cameraPreset('cue',state,shot);}
  leaveAim(){this.aiming=false;this.keys.clear();this.cameraPreset('walk');}
  cameraPreset(name,state=null,shot=null){
    if(name!==this.view){
      this.walkYaw=0;
      if(this.walkLook)this.pointerStart=null;
      this.walkLook=null;
    }
    this.view=name;
    for(const obj of this.overhead||[])obj.visible=name!=='top';
    this.camera=name==='top'?this.ortho:this.perspective;
    this.controls.object=this.camera;
    this.controls.enableRotate=name!=='top'&&name!=='walk'&&name!=='cue';
    if(name!=='cue')this.aiming=false;
    if(name==='top'){
      this.camera.up.set(-1,0,0);this.camera.position.set(0,6,0);this.controls.target.set(0,0,0);
    }else if(name==='walk'){
      this.walkUpdate();
    }else if(name==='cue'&&state&&shot){
      this.aiming=true;this.aimCamera(state,shot);
    }else{
      this.camera.position.set(2.5,2.8,3.7);this.controls.target.set(0,0,-.05);
    }
    this.resize();this.controls.update();
  }
  walkUpdate(){
    const width=this.table?.width||1.778,length=this.table?.length||3.569;
    const x=Math.cos(this.walkAngle)*(width/2+1),z=-Math.sin(this.walkAngle)*(length/2+1);
    this.camera.position.set(x,this.crouch?.085:1.12,z);
    const c=Math.cos(this.walkYaw),s=Math.sin(this.walkYaw);
    this.controls.target.set(x-x*c+z*s,this.crouch?.035:.025,z-x*s-z*c);
    this.controls.minPolarAngle=0;this.controls.maxPolarAngle=Math.PI*.5;this.controls.update();
  }
  setViewZoom(value){this.perspective.zoom=this.ortho.zoom=value;this.perspective.updateProjectionMatrix();this.ortho.updateProjectionMatrix();}
  resize(){const w=this.host.clientWidth,h=this.host.clientHeight,aspect=w/h;this.renderer.setSize(w,h);this.perspective.aspect=aspect;this.perspective.updateProjectionMatrix();const extent=Math.max(1.35,2.1/aspect);this.ortho.left=-extent*aspect;this.ortho.right=extent*aspect;this.ortho.top=extent;this.ortho.bottom=-extent;this.ortho.updateProjectionMatrix();}
  intersection(event){const rect=this.renderer.domElement.getBoundingClientRect();const ray=new THREE.Raycaster();ray.setFromCamera(new THREE.Vector2((event.clientX-rect.left)/rect.width*2-1,-(event.clientY-rect.top)/rect.height*2+1),this.camera);const hit=new THREE.Vector3();if(!ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0,1,0),0),hit)||!this.table)return null;return {xy:tableFromWorld(this.table,hit.x,hit.z),ray};}
  bind() {
    const el = this.renderer.domElement;
    const pickedBall = hit => hit.ray.intersectObjects([...this.balls.values()])
      .find(result => result.object.visible)?.object.userData.ballId;
    const clicked = event => this.pointerStart
      && Math.hypot(event.clientX-this.pointerStart[0], event.clientY-this.pointerStart[1]) < 6;
    const resetPointer = () => { this.pointerStart = null; this.dragId = null; };
    el.addEventListener('contextmenu', event => event.preventDefault());
    el.addEventListener('pointerdown', event => {
      if (this.view==='walk' && event.pointerType==='mouse'
          && (event.button===2 || (event.button===0 && !this.edit))) {
        this.walkLook={id:event.pointerId,x:event.clientX,y:event.clientY,yaw:this.walkYaw,dragging:false};
        el.setPointerCapture(event.pointerId);
      }
      if (event.button !== 0) return;
      const hit = this.intersection(event);
      if (!hit) return;
      this.pointerStart = [event.clientX, event.clientY];
      if (this.edit && !this.placement.enabled) {
        this.dragId = pickedBall(hit);
        if (this.dragId) el.setPointerCapture(event.pointerId);
      }
    });
    el.addEventListener('pointermove', event => {
      const look=this.walkLook;
      if(look?.id===event.pointerId){
        const dx=event.clientX-look.x,dy=event.clientY-look.y;
        if(look.dragging||Math.hypot(dx,dy)>=6){
          look.dragging=true;
          this.walkYaw=THREE.MathUtils.clamp(look.yaw+dx*.005,-Math.PI/2,Math.PI/2);
          this.walkUpdate();
          return;
        }
      }
      const hit = this.intersection(event);
      if (!hit) return;
      if (this.placement.enabled && !this.placement.locked) {
        if (validPlacement(hit.xy, this.inputState, this.table, this.physics)) {
          this.floatingCue = hit.xy;
          this.balls.get('cue')?.position.copy(this.world(...hit.xy, this.physics.radius));
        }
      } else if (this.dragId && !clicked(event)) {
        this.balls.get(this.dragId)?.position.copy(this.world(...hit.xy, this.physics.radius));
      }
    });
    el.addEventListener('pointerup', event => {
      if(this.walkLook?.id===event.pointerId){
        const {dragging}=this.walkLook;
        this.walkLook=null;
        if(dragging){resetPointer();return;}
      }
      if (event.button !== 0) return;
      const hit = this.intersection(event), id = this.dragId, click = clicked(event);
      resetPointer();
      if (!hit) {
        if (id && this.inputState) this.setBalls(this.inputState);
        return;
      }
      if (this.placement.enabled) {
        if (!this.placement.locked) {
          if (validPlacement(hit.xy, this.inputState, this.table, this.physics)) this.onPlace?.(hit.xy, true);
        } else if (pickedBall(hit) === 'cue') this.onPlace?.(null, false);
        else this.onAim(hit.xy);
      } else if (this.edit && click && this.onEditPoint) {
        this.onEditPoint(hit.xy, id);
      } else if (id) this.onMove(id, hit.xy);
      else if (click) this.onAim(hit.xy);
    });
    el.addEventListener('pointercancel', () => {
      this.walkLook=null;
      if (this.dragId && this.inputState) this.setBalls(this.inputState);
      resetPointer();
    });
    el.addEventListener('lostpointercapture', event => {
      if(this.walkLook?.id===event.pointerId){
        this.walkLook=null;resetPointer();
      }
    });
  }
}
