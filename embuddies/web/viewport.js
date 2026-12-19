/* Display meshes live outside the physics model. MuJoCo supplies every rigid pose. */
function createViewport(canvas,hooks){
 const T=THREE, V=(...v)=>new T.Vector3(...v), Z=V(0,0,1), scene=new T.Scene(),camera=new T.PerspectiveCamera(41,1,.005,50);
 camera.up.copy(Z);
 const gl=new T.WebGLRenderer({canvas,antialias:true,alpha:false});
 gl.setPixelRatio(Math.min(2,devicePixelRatio));gl.shadowMap.enabled=true;gl.shadowMap.type=T.PCFSoftShadowMap;
 gl.toneMapping=T.ACESFilmicToneMapping;gl.toneMappingExposure=1.04;
 const env=document.createElement('canvas');env.width=1024;env.height=512;
 const ctx=env.getContext('2d'),grad=ctx.createLinearGradient(0,0,0,512);
 for(const [t,c] of [[0,'#8b97a7'],[.45,'#525b68'],[.53,'#20242b'],[1,'#424a52']])grad.addColorStop(t,c);
 ctx.fillStyle=grad;ctx.fillRect(0,0,1024,512);
 for(const [x,y,w,h,c] of [[32,42,216,154,'#ffffff'],[360,0,38,280,'#f0f7ff'],[640,120,240,95,'#e0edff'],[890,125,12,95,'white'],[0,315,1024,15,'#8892a2']]){
  ctx.fillStyle=c;ctx.fillRect(x,y,w,h)
 }
 const tex=new T.CanvasTexture(env);tex.colorSpace=T.SRGBColorSpace;tex.mapping=T.EquirectangularReflectionMapping;
 scene.environment=tex;scene.background=new T.Color(0x1c2027);scene.fog=new T.FogExp2(0x202630,.24);
 function lamp(color,p,intensity,shadow=false){
  const l=new T.DirectionalLight(color,intensity);l.position.set(...p);scene.add(l);
  if(shadow){l.castShadow=true;l.shadow.mapSize.set(2048,2048);Object.assign(l.shadow.camera,{left:-1,right:1,top:1,bottom:-1,near:.1,far:7});l.shadow.normalBias=.00065;l.shadow.bias=-.00008}
  return l
 }
 const key=lamp(0xfff4e3,[-1.35,-1.1,2.6],2.65,true), rim=lamp(0xc9ddff,[1,1.7,1.25],2.2);
 scene.add(new T.HemisphereLight(0xf2f7ff,0x8d96ac,.67));
 const mat=(color,metalness=.6,roughness=.32)=>new T.MeshStandardMaterial({color,metalness,roughness,envMapIntensity:1.35});
 function mesh(parent,g,m,x=0,y=0,z=0){
  const node=new T.Mesh(g,m);node.position.set(x,y,z);node.receiveShadow=node.castShadow=true;parent.add(node);return node
 }
 const floor=mesh(scene,new T.PlaneGeometry(80,80),mat(0x252b33,.04,.87),0,0,-.002);
 floor.castShadow=false;
 const grid=new T.GridHelper(20,200,0x626e80,0x464f5b);grid.rotation.x=Math.PI/2;grid.position.z=-.0015;grid.material.transparent=true;grid.material.opacity=.45;scene.add(grid);
 const cell=new T.Group();scene.add(cell);
 const group=p=>{const g=new T.Group();p.add(g);return g};
 function box(p,w,d,h,m,x=0,y=0,z=0,r=.002){
  const g=new T.BoxGeometry(w,d,h,6,6,6),pos=g.attributes.position,n=g.attributes.normal;
  r=Math.min(r,w*.36,d*.36,h*.36);
  const ext=V(w/2-r,d/2-r,h/2-r);
  for(let i=0;i<pos.count;i++){
   const a=V().fromBufferAttribute(pos,i),b=a.clone().clamp(ext.clone().negate(),ext),u=a.sub(b).normalize();
   b.addScaledVector(u,r);pos.setXYZ(i,b.x,b.y,b.z);n.setXYZ(i,u.x,u.y,u.z)
  }
  return mesh(p,g,m,x,y,z)
 }
 function cyl(p,r,h,m,x=0,y=0,z=0,sides=64){
  const o=mesh(p,new T.CylinderGeometry(r,r,h,sides),m,x,y,z);o.rotation.x=Math.PI/2;return o
 }
 function ring(p,r,z,m,t=.001){return mesh(p,new T.TorusGeometry(r,t,8,64),m,0,0,z)}
 const parts=new Map(),bodies=[],shadows=[],target=V(0,0,.245);
 let data,current,active=null,drag=null,dirty=false;
 function part(body,s,baked){
  const p=group(body);parts.set(s.id,p);p.userData.id=s.id;
  const scale=s.scale??1;
  p.scale.set(...(Array.isArray(scale)?scale:[scale,scale,scale]));
  p.position.fromArray(s.pos||[0,0,0]);
  const [w,x,y,z]=s.quat||[1,0,0,0];p.quaternion.set(x,y,z,w);
  const color=new T.Color().setRGB(...(s.rgba||[.35,.55,.8]).slice(0,3),T.SRGBColorSpace);
  const name=s.id, arm=data.machine&&(/^axis[0-9]+$/.test(body.name)||body.name==='base');
  const main=mat(color,arm?.55:.19,arm?.27:.42);
  const steel=mat(0xbec6d0,.88,.235),black=mat(0x252b32,.65,.32),dark=mat(0x10151b,.26,.46);
  p.userData.main=main;p.userData.finish=s.finish||'auto';p.userData.defaults=[main.metalness,main.roughness];
  const geom=group(p);p.userData.geometry=geom;
  function screws(r,h,k,rad){
   for(let i=0;i<k;i++){
    const a=2*Math.PI*i/k,x=r*Math.cos(a),y=r*Math.sin(a);
    cyl(geom,rad,.0016,steel,x,y,h,16);cyl(geom,rad*.52,.001,dark,x,y,h+.0008,6)
   }
  }
  if(s.kind==='cylinder'){
   const r=s.radius,h=s.height;
   cyl(geom,r,h,main);
   if(arm){
    for(const sign of [-1,1])ring(geom,r-.001,sign*(h/2-.001),steel,.0013);
    if(/^cover/.test(name)){
     cyl(geom,r*.77,.0015,black,0,0,h/2);ring(geom,r*.77,h/2+.0007,steel,.0007);
     screws(r*.865,h/2,8,.00245)
    }
    if(/^bolt/.test(name)){ring(geom,r*.76,h/2,steel);cyl(geom,r*.38,.001,dark,0,0,h/2,6)}
    if(/^hub/.test(name)){
     cyl(geom,r*.8,.003,steel,0,0,-h/2);cyl(geom,r*.69,.004,black,0,0,-h/2);
     for(let i=-2;i<=2;i++)ring(geom,r,i*.005,black,.0008)
    }
    if(name==='mount')screws(r*.89,h/2,10,.005);
    if(['tower','drive'].includes(name)){
     for(let i=0;i<4;i++)ring(geom,r,h/2-.008-i*.003,black,.0007);
     ring(geom,r,-h/2+.006,steel,.002)
    }
   }else ring(geom,r-.00065,h/2-.0006,main,.0007)
  }else if(s.kind==='box'){
   const [a,b,c]=s.size;
   box(geom,a,b,c,main,0,0,0,arm?.008:.002);
   if(/^beam/.test(name)&&arm){
    for(const sign of [-1,1]){
     box(geom,.012,b+.002,c+.002,black,sign*(a/2-.012),0,0,.006);
     box(geom,.004,b+.003,c+.003,steel,sign*(a/2-.021),0,0,.006);
    }
    box(geom,a*.56,.023,.003,black,0,0,c/2);
    for(let i=-2;i<=2;i++)box(geom,a*.18,.001,.0008,steel,0,i*.003,c/2+.0015);
   }
   if(/^strip/.test(name)&&arm){
    for(const sign of [-1,1])cyl(geom,.0025,.001,steel,sign*(a/2-.008),-b/2,0,12).rotation.x=0
   }
   if(name==='wrist'&&arm)for(let i=-3;i<=3;i++)box(geom,.018,.0025,.001,dark,0,i*.009,c/2);
   if(arm&&['left','right'].includes(name))for(let i=0;i<7;i++)box(geom,.002,.002,.028,dark,.005+i*.004,name==='left'?b/2:-b/2,0);
   if(data.machine&&name==='surface'&&body.name==='table'){
    main.metalness=.7;main.roughness=.44;p.userData.defaults=[.7,.44];
    const plate=document.createElement('canvas');plate.width=1536;plate.height=1024;
    const g=plate.getContext('2d');g.fillStyle='#fafafa';g.fillRect(0,0,1536,1024);
    for(let i=1;i<24;i++)for(let j=1;j<16;j++){
     const x=i*64,y=j*64;
     for(const [offset,r,fill] of [[1,6,'#ffffff'],[0,5,'#545960'],[-1,3.5,'#212936']]){
      g.beginPath();g.arc(x,y+offset,r,0,Math.PI*2);g.fillStyle=fill;g.fill()
     }
    }
    const map=new T.CanvasTexture(plate);map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
    mesh(geom,new T.PlaneGeometry(a-.008,b-.008),new T.MeshStandardMaterial({map,color,roughness:.43,metalness:.56}),0,0,c/2+.0001);
    p.userData.plate=geom.children.at(-1).material;
    for(const side of [-1,1])for(let i=-1;i<=1;i++)box(geom,a-.014,.001,.0035,dark,0,side*b/2,i*.014)
   }
  }else if(s.kind==='sphere')mesh(geom,new T.SphereGeometry(s.radius,48,32),main);
  else{
   const geo=new T.BufferGeometry();
   geo.setAttribute('position',new T.Float32BufferAttribute(baked.vertices.flat(),3));geo.setIndex(baked.faces.flat());geo.computeVertexNormals();
   p.updateMatrix();geo.applyMatrix4(p.matrix.clone().invert());mesh(geom,geo,main)
  }
  finish(p,s.finish);p.userData.initial=p.position.clone();p.userData.rgb=color.clone()
 }
 function finish(p,key){
  const m=p.userData.main;[m.metalness,m.roughness]=({steel:[.91,.22],satin:[.72,.42],coat:[.28,.29],polymer:[.04,.64]})[key]||p.userData.defaults;
  if(p.userData.plate){const a=p.userData.plate;a.color.copy(m.color);a.metalness=m.metalness;a.roughness=m.roughness}
 }

 const marker=new T.Box3Helper(new T.Box3(),0x72bbff);scene.add(marker);marker.visible=false;
 const handles=group(scene);handles.visible=false;
 for(let i=0;i<3;i++){
  const v=V().setComponent(i,1),m=new T.MeshBasicMaterial({color:[0xfc6356,0x8ddd85,0x60a8ff][i],depthTest:false,depthWrite:false});
  for(const [g,d] of [[new T.CylinderGeometry(.003,.003,.104,10),.052],[new T.ConeGeometry(.009,.026,16),.115]]){
   const o=mesh(handles,g,m);o.quaternion.setFromUnitVectors(V(0,1,0),v);o.position.copy(v.multiplyScalar(1)).multiplyScalar(d);o.renderOrder=20;o.userData.axis=i;o.castShadow=false
  }
 }
 function dispose(){
  cell.traverse(o=>{o.geometry?.dispose();o.material?.map?.dispose();o.material?.dispose()});cell.clear();bodies.length=0;shadows.length=0;parts.clear();active=null;dirty=false
 }
 function load(doc){
  dispose();data=doc;
  data.machine=doc.scene.bodies.some(b=>b.id==='axis1'&&b.parts.some(p=>p.id==='tower'))&&doc.scene.bodies.some(b=>b.id==='table');
  const plate=doc.scene.bodies.find(b=>b.id==='table')?.parts.find(p=>p.id==='surface'&&p.kind==='box');
  const deck=plate?(plate.pos?.[2]||0)+plate.size[2]*(typeof plate.scale==='number'?plate.scale:1)/2:0;

  const baked=new Map(doc.baked.bodies.flatMap(b=>b.parts.map(p=>[p.id,p])));
  for(const b of doc.scene.bodies){
   const node=group(cell);node.name=b.id;node.userData.free=b.joint?.type==='free';bodies.push(node);
   for(const s of b.parts)part(node,s,baked.get(s.id));
   if(data.machine&&plate&&(b.id==='base'||b.joint?.type==='free')){
    const c=document.createElement('canvas');c.width=c.height=128;
    const g=c.getContext('2d'),f=g.createRadialGradient(64,64,0,64,64,64);
    f.addColorStop(0,'#000000eb');f.addColorStop(.52,'#00000088');f.addColorStop(1,'#00000000');
    g.fillStyle=f;g.fillRect(0,0,128,128);
    const a=mesh(cell,new T.PlaneGeometry(1,1),new T.MeshBasicMaterial({transparent:true,map:new T.CanvasTexture(c),depthWrite:false}));
    a.castShadow=a.receiveShadow=false;shadows.push({node,a,deck,plate})
   }
  }
 }
 function render(){
  if(!data||!current||canvas.hidden)return;
  const {frame,cam}=current,[az,el,dist]=cam,ratio=canvas.clientWidth/canvas.clientHeight;
  if(!ratio||!isFinite(ratio))return;
  const [a,b]=[az,el].map(v=>v*Math.PI/180),r=dist*Math.max(.82,1.14/ratio);
  camera.aspect=ratio;camera.position.set(-Math.cos(a)*Math.cos(b),-Math.sin(a)*Math.cos(b),-Math.sin(b)).multiplyScalar(r).add(target);
  camera.lookAt(target);camera.updateProjectionMatrix();
  const poses=data.poses[frame]||data.poses[0];
  bodies.forEach((o,i)=>{const p=poses[i];o.position.fromArray(p);o.quaternion.set(p[4],p[5],p[6],p[3]);if(o.userData.offset)o.position.add(o.userData.offset)});
  for(const {node,a,deck,plate} of shadows){
   const bounds=new T.Box3().setFromObject(node),size=bounds.getSize(V()),pt=bounds.getCenter(V()),gap=Math.max(0,bounds.min.z-deck);
   a.position.set(pt.x,pt.y,deck+.00021);a.scale.set(size.x*1.8,size.y*1.8,1);
   a.material.opacity=.78*Math.exp(-40*gap);
   a.visible=Math.abs(pt.x)<plate.size[0]/2&&Math.abs(pt.y)<plate.size[1]/2
  }
  marker.visible=handles.visible=!!active;
  if(active){
   marker.box.setFromObject(active);marker.box.getCenter(handles.position);
   if(active.parent.userData.free)handles.quaternion.identity();else handles.quaternion.copy(active.parent.quaternion);handles.scale.setScalar(r*.8)
  }
  gl.setSize(canvas.clientWidth,canvas.clientHeight,false);gl.render(scene,camera)
 }
 function revert(){
  if(!active)return;
  active.parent.userData.offset=null;const u=active.userData;active.position.copy(u.initial);u.geometry.scale.setScalar(1);u.main.color.copy(u.rgb);finish(active,u.finish);dirty=false
 }
 function select(id){
  revert();active=parts.get(id);render();return active?.userData.finish||'auto'
 }
 function preview(pos,scale,color,key,offset){
  if(!active||!pos.every(Number.isFinite)||scale<=0||scale>5)return;
  if(active.parent.userData.free)active.parent.userData.offset=V(...offset);active.position.fromArray(pos);active.userData.geometry.scale.setScalar(scale);
  active.userData.main.color.set(color);finish(active,key);dirty=true;render()
 }
 const ray=new T.Raycaster();
 function screen(pos){const v=pos.clone().project(camera);return new T.Vector2(v.x*canvas.clientWidth/2,-v.y*canvas.clientHeight/2)}
 canvas.onpointerdown=e=>{
  if(!data)return;
  hooks.pause();canvas.setPointerCapture(e.pointerId);
  ray.setFromCamera({x:e.offsetX/canvas.clientWidth*2-1,y:1-e.offsetY/canvas.clientHeight*2},camera);
  const h=active&&ray.intersectObjects(handles.children)[0];
  drag={x:e.clientX,y:e.clientY,cam:current.cam.slice(),moved:false};
  if(h){
   const i=h.object.userData.axis,v=V().setComponent(i,.1).applyQuaternion(handles.quaternion);
   const line=screen(handles.position.clone().add(v)).sub(screen(handles.position));
   if(line.length()>4)Object.assign(drag,{i,line,start:active.parent.userData.free?(active.parent.userData.offset||V()).clone():active.position.clone()})
  }
 };
 canvas.onpointermove=e=>{
  if(!drag)return;
  const x=e.clientX-drag.x,y=e.clientY-drag.y;
  if(Math.hypot(x,y)<3&&!drag.moved)return;
  drag.moved=true;
  if(drag.line){
   const {i,line,start}=drag,delta=.1*(x*line.x+y*line.y)/line.lengthSq(),k=e.shiftKey?100:1000;
   const pos=start.clone().setComponent(i,Math.round((start.getComponent(i)+delta)*k)/k);
   if(active.parent.userData.free)active.parent.userData.offset=pos;else active.position.copy(pos);
   hooks.move(pos.toArray(),active.parent.userData.free);dirty=true;render()
  }else hooks.orbit(drag.cam,x,y)
 };
 canvas.onpointerup=e=>{
  if(drag&&!drag.moved&&!drag.line){
   let o=ray.intersectObject(cell,true)[0]?.object;
   while(o&&!o.userData.id)o=o.parent;
   if(o)hooks.pick(o.userData.id);else hooks.clear()
  }
  drag=null
 };
 canvas.onlostpointercapture=()=>drag=null;
 canvas.onwheel=e=>{e.preventDefault();hooks.zoom(e.deltaY)};
 canvas.addEventListener('webglcontextlost',hooks.failed);
 return {load,select,preview,render,draw(frame,cam){current={frame,cam};render()},clear(){revert();active=null;render()},lighting(v){key.intensity=2.65*v;rim.intensity=2.2*v;render()},grid(v){grid.visible=v;render()},get dirty(){return dirty}}
}
