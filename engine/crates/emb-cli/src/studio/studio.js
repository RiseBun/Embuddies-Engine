'use strict';
const el=id=>document.getElementById(id), screenEl=el('screen'), ctx=screenEl.getContext('2d');
const startCam=[63,-22,.88,1.55];
let useGPU=false,pivot=null;
async function fit(body=null){
 const rev=S.rev,result=await request('fit',{body});
 if(S.rev!==rev)return;
 pivot=result.focus;cam[2]=result.distance;
 await frame()
}
let S,selected,parts=[],cam=startCam.slice(),shown,playing=false,busy=false,drawing=false,queued=false,drag,resizeTimer;
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function status(t,error=false){el('status').textContent=t;el('status').classList.toggle('error',error)}
async function request(path,data={},binary=false){
 const upload=data instanceof Blob;
 const r=await fetch('/'+path,{method:'POST',headers:{'X-Emb-Studio':'1','Content-Type':upload?'application/octet-stream':'application/json'},body:upload?data:JSON.stringify({rev:S?.rev,...data})});
 if(!r.ok)throw Error(await r.text());
 return binary?r.arrayBuffer():r.json()
}
function number(id){
 const x=el(id).valueAsNumber;if(!Number.isFinite(x))throw Error('请输入有效数字');return x
}
function body(){return S.scene.bodies.find(b=>b.id===selected)}
function partChanged(){
 const entry=parts[el('part').selectedIndex];
 el('fields').hidden=!entry;if(!entry)return;
 const [p,visual]=entry;
 const dims=el('dims');dims.replaceChildren();
 if(visual||!body().inertial){
  const names={box:['尺寸 X','尺寸 Y','尺寸 Z'],sphere:['半径'],cylinder:['半径','高度']}[p.kind]||[];
  const values=p.kind==='box'?p.size:[p.radius,p.height];
  names.forEach((label,i)=>{
   const row=document.createElement('label'),x=document.createElement('input');
   x.id='dim'+i;x.type='number';x.min='.00001';x.step='.001';x.value=values[i];
   row.append(label+' m',x);dims.append(row)
  })
 }
 el('color').value='#'+(p.rgba||[.35,.55,.8]).slice(0,3).map(v=>Math.round(clamp(v,0,1)*255).toString(16).padStart(2,'0')).join('');
 el('finish').value=p.finish||'auto';
 el('friction').disabled=visual;el('friction').value=visual?'':p.friction??.7;
 el('density').disabled=visual||!!body().inertial;el('density').value=visual?'':p.density??'';
}
function selectBody(id,part){
 selected=id;const b=body();
 el('selection').textContent=id;el('body').textContent=id;el('type').textContent=b.joint?.type||'static';
 ['x','y','z'].forEach((k,i)=>el(k).value=b.pos?.[i]??0);
 parts=[...(b.visuals||[]).map(p=>[p,true]),...(b.parts||[]).map(p=>[p,false])];
 el('part').replaceChildren(...parts.map(([p,v])=>new Option((v?'外观 · ':'碰撞 · ')+p.id,p.id)));
 if(part)el('part').value=part;
 partChanged();
 for(const btn of el('tree').children)btn.classList.toggle('selected',btn.dataset.id===id);
}
function tracking(){return S.driver==='servo'||S.driver==='ppo'||S.driver==='residual'}
function refresh(full){
 if(full){
  el('lab').hidden=!S.desktop;displayLab();
  el('load').hidden=el('samples').hidden=S.driver!=='servo';
  el('name').textContent=S.scene.name||'Engine JSON';el('total').textContent=S.scene.bodies.length;
  el('tree').replaceChildren(...S.scene.bodies.map(b=>{
    const btn=document.createElement('button');btn.className='node'+(b.parent?' child':'');btn.dataset.id=b.id;btn.textContent=b.id;
    btn.onclick=()=>selectBody(b.id);btn.ondblclick=safe(()=>fit(b.id));return btn
  }));
  el('joints').replaceChildren(...S.joints.map((name,i)=>{
    const label=document.createElement('label'),inp=document.createElement('input');inp.type='number';inp.step='.001';
    inp.disabled=S.driver!=='manual'&&!tracking();inp.value=tracking()?(S.scene.task?.goal?.[i]??S.row.qpos[i]):S.row.qpos[i];label.append(name,inp);return label
  }));
  el('apply').hidden=(S.driver!=='manual'&&!tracking())||!S.joints.length;
  el('apply').textContent=tracking()?'应用目标并复位':'执行一个控制周期';
  selectBody(body()?.id||S.scene.bodies.find(b=>b.joint)?.id||S.scene.bodies[0].id);
 }
 el('driver').textContent=S.driver.toUpperCase();
 el('undo').disabled=!S.undo;el('redo').disabled=!S.redo;
 el('time').max=S.length;el('time').value=S.at;
 el('index').textContent=S.at+' / '+S.length;
 el('metrics').textContent=S.physics.toUpperCase()+' · T '+(S.row.time||0).toFixed(3)+' s　·　'+S.row.ncon+' contacts　·　r'+S.rev;
 [...el('joints').querySelectorAll('input')].forEach((x,i)=>{if(x.disabled)x.value=S.row.qpos[i].toFixed(5)});
 if(tracking()&&S.joints.length){
  const err=S.joints.map((_,i)=>Math.abs(S.row.qpos[i]-(S.scene.task?.goal?.[i]??0)));
  el('metrics').textContent+=' · max |Δq| '+Math.max(...err).toFixed(5);
  [...el('joints').querySelectorAll('label')].forEach((label,i)=>{label.firstChild.textContent=S.joints[i]+' '+S.row.qpos[i].toFixed(3)});
 }
 el('play').disabled=!S.length;el('step').disabled=S.at>=S.length;
}
function options(){
 const mode=el('view').value,r=el('surface').getBoundingClientRect();
 cam[3]=clamp(r.width/Math.max(r.height,1),.6,2.6);
 return {cam:cam.slice(),focus:pivot,gpu:useGPU,quality:mode==='quality',flat:mode==='flat',collision:mode==='collision'}
}
async function frame(draft=false){
 if(!S)return;
 if(drawing){queued=true;return}
 drawing=true;
 const rev=S.rev,params=options();
 try{
  const buf=await request('frame',{...params,draft},true);
  if(rev!==S.rev)return;
  const header=new DataView(buf),w=header.getUint32(0,true),h=header.getUint32(4,true),rgb=new Uint8Array(buf,8);
  if(rgb.length!==3*w*h)throw Error('图像长度异常');
  const im=ctx.createImageData(w,h);
  for(let p=0,j=0;p<rgb.length;){im.data[j++]=rgb[p++];im.data[j++]=rgb[p++];im.data[j++]=rgb[p++];im.data[j++]=255}
  screenEl.width=w;screenEl.height=h;ctx.putImageData(im,0,0);
  shown={rev,...params};el('gpu').textContent=params.gpu?'RUST · CUDA':'RUST · CPU';el('mode').textContent='PERSPECTIVE   '+w+' × '+h;
 }catch(e){if(rev===S.rev)status(e.message,true)}
 finally{drawing=false;if(queued){queued=false;frame(!!drag||playing)}}
}
function pause(){playing=false;el('play').textContent='播放'}
async function change(op,data={},draft=false){
 if(busy||!S){status('请等待当前操作完成');return false;}
 busy=true;
 try{
  const result=await request(op,data);
  S={...S,...result};refresh(!!result.scene);
  status(op==='control'?'控制器已切换 · 点击播放':op==='seek'?'物理步进完成':'已更新场景 · 尚未导出');
  if(op==='robot'||op==='load'){
   pivot=null;cam=startCam.slice();
   if(op==='robot'||data.scene?.urdf){await fit();return true}
  }
  await frame(draft);return true
 }catch(e){pause();status(e.message,true);return false}
 finally{busy=false}
}
function patch(ops){pause();return change('edit',{ops})}
function safe(fn){return async(...args)=>{try{await fn(...args)}catch(e){status(e.message,true)}}}
el('part').onchange=partChanged;
el('move').onclick=safe(()=>patch([{op:'body',body:selected,value:{pos:['x','y','z'].map(number)}}]));
el('material').onclick=safe(async()=>{
 const [p,visual]=parts[el('part').selectedIndex],name=selected;
 const value={finish:el('finish').value,rgba:[...el('color').value.slice(1).match(/../g).map(x=>parseInt(x,16)/255),p.rgba?.[3]??1]};
 for(const k of ['friction','density'])if(!el(k).disabled&&el(k).value!=='')value[k]=number(k);
 const ops=[{op:visual?'visual':'part',body:name,part:p.id,value}];
 if(el('dims').childElementCount){
   const geo={kind:p.kind};
   if(p.kind==='box')geo.size=['dim0','dim1','dim2'].map(number);
   else{geo.radius=number('dim0');if(p.kind==='cylinder')geo.height=number('dim1')}
   if(Object.keys(geo).some(k=>JSON.stringify(p[k])!==JSON.stringify(geo[k]))){
    if(p.sectors!=null)geo.sectors=p.sectors;
    ops.push({op:visual?'visual_geometry':'geometry',body:name,part:p.id,value:geo})
   }
 }
 if(await patch(ops))selectBody(name,p.id)
});
el('add').onclick=safe(async()=>{
 const kind=el('shape').value;let i=1;
 while(S.scene.bodies.some(b=>b.id===kind+'_'+i))i++;
 const id=kind+'_'+i,part={kind,id:'shape',density:550,friction:.7,rgba:[.34,.61,.69,1],finish:'coat'};
 if(kind==='box')part.size=[.06,.06,.06];
 else{part.radius=.03;if(kind==='cylinder')part.height=.06}
 const b={id,pos:[.16,-.10,.18],parts:[part]};
 if(el('free').checked)b.joint={type:'free'};
 for(let k=0;k<25&&S.scene.bodies.some(other=>other.pos&&Math.hypot(...other.pos.map((v,j)=>v-b.pos[j]))<.08);k++)b.pos[2]+=.085;
 if(await patch([{op:'add_body',value:b}]))selectBody(id)
});
el('remove').onclick=()=>patch([{op:'remove_body',body:selected}]);
el('edit').onclick=safe(()=>patch(JSON.parse(el('ops').value)));
for(const k of ['undo','redo'])el(k).onclick=()=>{pause();change(k)};
el('samples').onchange=safe(async()=>{
 const builtin=el('samples').value;el('samples').value='';
 if(!builtin)return;
 pause();await change('load',{builtin})
});
el('load').onclick=()=>el('file').click();
el('file').onchange=safe(async()=>{
 const files=[...el('file').files];el('file').value='';
 if(!files.length)return;
 pause();
 const rev=S.rev;
 if(files.length===1&&files[0].name.toLowerCase().endsWith('.json')){
  if(files[0].size>16000000)throw Error('Engine JSON 文件不能超过 16 MB');
  const scene=JSON.parse(await files[0].text());
  if(rev!==S.rev)throw Error('场景已更新，请重新打开文件');
  await change('load',{scene});
  return;
 }
 if(files.filter(f=>f.name.toLowerCase().endsWith('.urdf')).length!==1)throw Error('选择一个 URDF 和它引用的 OBJ / STL 文件');
 const header={rev,files:files.map(({name,size})=>({name,size}))};
 const upload=new Blob([JSON.stringify(header)+'\n',...files]);
 if(upload.size>8*1024*1024)throw Error('模型与网格合计不能超过 8 MiB');
 await change('robot',upload)
});
el('save').onclick=()=>{
 const a=document.createElement('a');a.download='scene-r'+S.rev+'.json';
 a.href=URL.createObjectURL(new Blob([JSON.stringify(S.scene)],{type:'application/json'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
};
function seek(to,action){pause();return change('seek',{to,action})}
el('time').onchange=()=>seek(+el('time').value);
el('reset').onclick=()=>seek(0);
el('step').onclick=()=>seek(S.at+1);
el('apply').onclick=safe(()=>{
 const values=[...el('joints').querySelectorAll('input')].map(x=>x.valueAsNumber);
 if(!values.every(Number.isFinite))throw Error('请填写有效的关节目标');
 return tracking()?patch([{op:'goal',value:values}]):seek(S.at+1,values)
});
el('play').onclick=async()=>{
 if(playing){pause();frame();return}
 if(busy)return;
 playing=true;el('play').textContent='暂停';
 if(S.at>=S.length)await change('seek',{to:0},true);
 while(playing&&S.at<S.length)if(!await change('seek',{to:S.at+1},true))break;
 pause();frame()
};
function uv(e){
 const box=screenEl.getBoundingClientRect(),scale=Math.min(box.width/screenEl.width,box.height/screenEl.height);
 const w=screenEl.width*scale,h=screenEl.height*scale;
 return [(e.clientX-box.left-(box.width-w)/2)/w,(e.clientY-box.top-(box.height-h)/2)/h]
}
screenEl.oncontextmenu=e=>e.preventDefault();
screenEl.onpointerdown=e=>{
 if(!shown||busy||playing||shown.rev!==S.rev)return;
 const start=uv(e);if(start.some(x=>x<0||x>1))return;
 screenEl.setPointerCapture(e.pointerId);
 drag={start,x:e.clientX,y:e.clientY,cam:cam.slice(),axis:e.button===2?'rotate':el('tool').value,view:shown}
};
screenEl.onpointermove=e=>{
 if(!drag||drag.axis!=='rotate')return;
 cam[0]=((drag.cam[0]-(e.clientX-drag.x)*.4)%360);
 cam[1]=clamp(drag.cam[1]-(e.clientY-drag.y)*.3,-89,0);frame(true)
};
screenEl.onpointercancel=()=>{drag=null;frame()};
screenEl.onpointerup=safe(async e=>{
 if(!drag)return;
 const d=drag;drag=null;
 const moved=Math.hypot(e.clientX-d.x,e.clientY-d.y)>3;
 if(moved&&d.axis==='rotate'){frame();return}
 const hit=await request('pick',{...d.view,uv:d.start,end:moved?uv(e):d.start,axis:moved?d.axis:'screen',snap:el('snap').checked ? .005 : 0});
 if(!hit.hit){status('未选中物体');return}
 selectBody(hit.body,hit.part);
 if(moved){
  if(body().parent)throw Error('子节点请通过局部位置编辑');
  const pos=hit.delta.map((v,i)=>v+(body().pos?.[i]||0));
  await patch([{op:'body',body:hit.body,value:{pos}}])
 }else status(hit.body+' / '+hit.part+'　'+hit.point.map(x=>x.toFixed(3)).join(', ')+' m')
});
function settle(){clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>frame(),180)}
screenEl.onwheel=e=>{e.preventDefault();cam[2]=clamp(cam[2]*Math.exp(e.deltaY*.001),pivot ? .01:.25,pivot?100:6);frame(true);settle()};
el('view').onchange=()=>frame();
el('fit').onclick=safe(()=>fit());
el('home').onclick=()=>{pivot=null;cam=startCam.slice();frame()};
window.onresize=settle;
el('gpu').onclick=()=>{useGPU=!useGPU;frame()};

let training=null,labTimer,labSeq=0;
function displayLab(){
 if(!S?.desktop)return;
 const active=['training','stopping'].includes(training?.state),report=training?.report;
 el('train').hidden=active||S.driver!=='servo';
 el('train').disabled=!S.joints.length||!S.scene.task?.goal;
 el('cancel').hidden=!active;
 el('cancel').disabled=training?.state==='stopping';
 el('progress').hidden=!active;
 el('policy').hidden=!report||active;
 el('policy').textContent=report&&S.scene_sha256!==report.scene_sha256?'跨场景试用策略':'使用策略并复位';
 el('servo').hidden=S.driver==='servo';
 el('download').hidden=!report||active;
 el('importPolicy').disabled=!!active;
 for(const id of ['device','worlds','updates','seed'])el(id).disabled=!!active;
}
async function updateLab(op='lab',arg={}){
 const seq=++labSeq;
 clearTimeout(labTimer);
 try{
  const x=await request(op,arg);
  if(seq!==labSeq)return;
  training=x;displayLab();
  const p=x.progress,r=x.report;
  if(p){
   el('progress').max=p.total;el('progress').value=p.done;
   el('labStatus').textContent=x.state==='stopping'?'等待本轮结束':p.done+' / '+p.total+(p.done?' · 奖励 '+p.reward.toFixed(3):' · 初始化');
   labTimer=setTimeout(()=>updateLab(),450);
  }else{
   el('labStatus').textContent=({idle:'等待训练',ready:'训练完成',cancelled:'已取消',failed:x.error})[x.state];
  }
  const line=(name,a)=>name+' '+a[0].held5+' → '+a[1].held5+' / '+r.worlds+'\nMAE '+a[0].mae.toFixed(4)+' → '+a[1].mae.toFixed(4);
  el('scores').textContent=r?['最近完成 · '+r.elapsed_s.toFixed(2)+' s',r.gpu||'CPU · '+r.workers+' 线程','末 5 步达标数 · 归一化误差',line('普通',r.normal),line('扰动',r.stress),'场景 '+r.scene_sha256.slice(0,8)].join('\n'):'';
 }catch(e){
  if(seq!==labSeq)return;
  status(e.message,true);
  if(op!=='lab'||training?.progress)labTimer=setTimeout(()=>updateLab(),1200)
 }
}
el('train').onclick=safe(()=>{
 pause();return updateLab('train',{worlds:number('worlds'),updates:number('updates'),seed:number('seed'),device:el('device').value})
});
el('cancel').onclick=()=>updateLab('cancel',{id:training.id});
el('policy').onclick=()=>{pause();return change('control',{mode:'policy',sha:training.report.policy_sha256})};
el('servo').onclick=()=>{pause();return change('control',{mode:'servo'})};
el('download').onclick=safe(async()=>{
 const pkg=await request('checkpoint');
 if(pkg.report.policy_sha256!==training.report.policy_sha256)throw Error('策略已更新，请刷新');
 const a=document.createElement('a');a.download='tracking-'+pkg.report.policy_sha256.slice(0,10)+'.json';
 a.href=URL.createObjectURL(new Blob([JSON.stringify(pkg)],{type:'application/json'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
});
el('importPolicy').onclick=()=>el('weights').click();
el('weights').onchange=safe(async()=>{
 const f=el('weights').files[0];el('weights').value='';if(!f)return;
 if(f.size>1000000)throw Error('策略文件超出大小限制');
 pause();await change('control',{mode:'policy',package:JSON.parse(await f.text())})
});

safe(async()=>{S=await request('state');
 if(S.driver==='servo'){startCam.splice(0,3,113,-28,.78);cam=startCam.slice()}
 if(S.cuda){useGPU=true;el('gpu').disabled=false;el('gpu').title=S.cuda.device+' · 点击切换 CPU / CUDA'}
 refresh(true);if(S.desktop)updateLab();status('本机 · 已连接');await frame()})();
