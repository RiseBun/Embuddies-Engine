'use strict';
const $=id=>document.getElementById(id), el=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n};
let S,selected,step=0,playing=false,busy=false,seq=0,msgTimer,cam=[115,-26,1.92],pending=false,queued=false;
const num=x=>Number(x).toFixed(3), paint=a=>'#'+a.slice(0,3).map(c=>Math.round(255*c).toString(16).padStart(2,'0')).join('');
function message(text,ms=4000){
 clearTimeout(msgTimer);$('message').textContent=text;$('message').hidden=!text;
 if(ms)msgTimer=setTimeout(()=>{$('message').hidden=true},ms)
}
async function api(url,init){
 const r=await fetch(url,init);
 const data=await r.json().catch(()=>({error:'服务暂不可用，请检查日志'}));
 if(!r.ok)throw Error(data.error||r.statusText);
 return data
}
async function action(op,p={},note='正在验证场景…'){
 if(busy)return;
 if(moveDraft&&op!=='move_body')return message('请先保存或放弃移动预览');
 busy=true;pause();message(note,0);
 try{
 const query=new URLSearchParams({key:S.key});
  if(op==='obj'||op==='stl')query.set('unit',$('assetUnits').value);
  const state=await api('/action/'+op+'?'+query,{method:'POST',headers:{'X-Studio':S.nonce},body:p instanceof File?p:JSON.stringify(p)});
 if(op==='obj'||op==='stl')selected=state.bodies.at(-1).parts[0];
 setState(state);message('');
 if(['rua','policy','tabletop','arm_demo'].includes(op))play()
 }catch(e){message(e.message,8000)}
 finally{busy=false}
}
function tab(panel){
 for(const b of document.querySelectorAll('nav button')){
 const on=b.dataset.panel===panel;b.classList.toggle('active',on);$(b.dataset.panel).hidden=!on
 }}
for(const b of document.querySelectorAll('nav button'))b.onclick=()=>{tab(b.dataset.panel);if(compact.matches)document.body.classList.add('fold')};
function showMass(body){
 const m=body.mass_properties;
 $('massProps').hidden=!m;
 if(!m)return;
 $('massSource').textContent=m.source==='explicit'?'使用指定惯量，编辑几何不会自动重算。':'由几何和密度计算，重叠部件分别计入质量。';
 const xyz=['X','Y','Z'];
 $('massCenter').replaceChildren(...m.center_m.map((v,i)=>el('span',xyz[i]+' '+(v*1000).toFixed(3))));
 const head=el('tr');
 head.append(el('th',''),...xyz.map(axis=>el('th',axis)));
 $('massTensor').replaceChildren(head,...m.inertia_kg_m2.map((row,i)=>{
   const tr=el('tr');
   tr.append(el('th',xyz[i]),...row.map(x=>{
     const td=el('td',x===0?'0':x.toExponential(2));
     td.title=String(x);
     return td;
   }));
   return tr;
 }));
 $('massExport').onclick=()=>{
   const link=el('a');
   link.download=body.id+'-mass.json';
   link.href=URL.createObjectURL(new Blob([JSON.stringify(m,null,2)],{type:'application/json'}));
   link.click();
   setTimeout(()=>URL.revokeObjectURL(link.href),1000);
 };
}
function choose(b,p,btn){
 $('modeling').hidden=!p.recipe;
 $('recipe').value=p.recipe?JSON.stringify(p.recipe,null,2):'';
 selected=p;$('finish').value=p.finish||'auto';$('draft').hidden=true;if(loaded===S.key)viewport?.select(p.id);
 document.querySelectorAll('#tree button').forEach(x=>x.classList.toggle('chosen',btn===x));
 $('part').textContent=p.visual?'外观 · '+p.id:p.id;$('body').textContent=b.id+' · '+p.kind+' · 刚体质量 '+num(b.mass)+' kg'+({cylinder_box:' · 旧版盒体近似',mesh_box:' · 旧版盒体近似',cylinder_48:' · 48 边圆柱接触',convex_cells:' · Rust 多凸体接触',convex_hull:' · 凸包接触（填平凹陷）'}[S.proxies?.[p.id]]||'');
 showMass(b);
 if(p.recipe?.kind==='bevel'){
  $('roundRadius').value=p.recipe.radius*1000;
  $('roundSegments').value=p.recipe.segments;
 }
 $('density').disabled=$('friction').disabled=!!p.visual;
 $('color').value=paint(p.color);$('scale').value=1;$('density').value=p.density;$('friction').value=p.friction;
 for(const [key,vec] of [['position',p.pos],['origin',b.pos]])$(key).replaceChildren(...vec.map((v,i)=>{
 const label=el('label','XYZ'[i]),input=el('input');input.type='number';input.step=.01;input.value=v;input.disabled=!!p.visual&&key==='origin';label.append(input);return label
 }))
}
$('revertSolid').onclick=()=>{$('recipe').value=JSON.stringify(selected.recipe,null,2)};
$('addTool').onclick=()=>{
 try{
  const base=JSON.parse($('recipe').value);
  const tool=$('toolShape').value==='box'?{kind:'box',size:[.02,.02,.1],pos:[0,0,0]}:{kind:'cylinder',radius:.01,height:.1,sectors:16,pos:[0,0,0]};
  $('recipe').value=JSON.stringify({kind:$('operation').value,operands:[base,tool]},null,2);
  $('recipe').scrollTop=$('recipe').scrollHeight;
 }catch(e){message('请先修正配方 JSON')}
};
$('roundPart').onclick=()=>{
 const radius=$('roundRadius').valueAsNumber/1000,segments=$('roundSegments').valueAsNumber;
 if(!(radius>0&&Number.isInteger(segments)&&segments>0&&segments<=8))return message('需要正半径和 1 到 8 的整数分段');
 try{
  const base=JSON.parse($('recipe').value);
  const source=base.kind==='bevel'?base.source:base;
  $('recipe').value=JSON.stringify({kind:'bevel',radius,segments,source},null,2);
 }catch(e){message('请先修正配方 JSON')}
};
$('buildSolid').onclick=()=>{
 try{action('geometry',{id:selected.id,recipe:JSON.parse($('recipe').value)},'正在重建网格与碰撞体…')}
 catch(e){message('请先修正配方 JSON')}
};
function renderTree(){
 $('tree').replaceChildren();let first;
 for(const b of S.bodies){
 const row=el('details'),summary=el('summary',b.id);summary.append(el('span',b.joint));row.append(summary);
 row.open=b.id==='axis2'||S.bodies.length<=3;
 for(const p of [...b.parts,...(b.visuals||[])]){
 const btn=el('button',p.visual?'外观 · '+p.id:p.id),dot=el('i');btn.dataset.part=p.id;btn.dataset.owner=b.id;dot.style.background=paint(p.color);btn.prepend(dot);
 btn.onclick=()=>{choose(b,p,btn);tab('edit');if(compact.matches)document.body.classList.add('fold')};row.append(btn);
 if(p.id===selected?.id&&b.id===selected.body){first=[b,p,btn];row.open=true}
 else if(!first || (!selected&&p.id==='cover1'))first=[b,p,btn]
 }
 $('tree').append(row)
 }
 if(first)choose(...first)
}
let checkedPatch=null;
function clearPatch(){
 checkedPatch=null;
 $('applyPatch').disabled=true;
 $('patchResult').textContent='';
}
$('patchDoc').oninput=clearPatch;
$('makePatch').onclick=()=>{
 if(!selected)return;
 clearPatch();
 $('patchDoc').value=JSON.stringify({ops:[{op:selected.visual?'visual':'part',body:selected.body,part:selected.id,value:{finish:'satin',rgba:[.35,.62,.76,1]}}]},null,2);
};
$('checkPatch').onclick=async()=>{
 if(busy||moveDraft)return message('请先完成当前操作');
 clearPatch();
 const raw=$('patchDoc').value,key=S.key;
 busy=true;
 try{
  const request=JSON.parse(raw);
  if(!Array.isArray(request.ops)||!request.ops.length)throw Error('请至少填写一个操作');
  const report=await api('/action/edit_preview?'+new URLSearchParams({key}),{method:'POST',headers:{'X-Studio':S.nonce},body:raw});
  if(raw!==$('patchDoc').value||key!==S.key)return;
  checkedPatch={raw,key,base:report.base};
  $('patchResult').textContent=report.operations+' 项修改 · '+report.parts.length+' 个零件 · 最大穿透 '+(report.penetration*1000).toFixed(3)+' mm';
  $('applyPatch').disabled=false;
 }catch(e){$('patchResult').textContent=e.message}
 finally{busy=false}
};
$('applyPatch').onclick=()=>{
 const patch=checkedPatch;
 if(!patch||patch.key!==S.key||patch.raw!==$('patchDoc').value)return clearPatch();
 action('edit_batch',{...JSON.parse(patch.raw),base:patch.base},'正在提交场景修改…');
};
function setState(state){
 if(!S||S.key!==state.key)clearPatch();
 if(state.runtime==='rust'&&state.bodies.some(b=>b.visuals?.length)&&!S?.bodies.some(b=>b.visuals?.length)){
  studioCamera=true;
  $('rustCamera').classList.add('on');
 }
 $('batchEdit').hidden=state.runtime!=='rust';
 pause();if(!S)$('worlds').value=state.default_worlds;S=state;step=0;
 const rust=S.runtime==='rust';
 clearMove(false);shown=null;$('moveTools').hidden=!rust;
 $('algo').querySelector('[value=rust_ppo]').hidden=!rust;
 $('rustCamera').hidden=!rust;$('quality').hidden=!rust;
 $('cameraGPU').hidden=!rust||!S.cuda_pick;
 if($('cameraGPU').hidden)cameraGPU=false;
 for(const id of ['gripRow','seedRow']){
  $(id).hidden=!S.arm_demo;
  $(id).style.display=S.arm_demo?'flex':'none';
 }
 $('pickRow').hidden=!S.arm_demo;
 $('pickRow').style.display=S.arm_demo?'flex':'none';
 const gpuPick=S.arm_demo&&S.cuda_pick;
 $('pickDeviceRow').hidden=!gpuPick;
 $('pickDeviceRow').style.display=gpuPick?'flex':'none';
 if(!gpuPick)$('pickDevice').value='cpu';
 $('armRow').hidden=!S.arm_demo;
 $('armRow').style.display=S.arm_demo?'flex':'none';
 $('response').hidden=!rust;
 $('limit-response').hidden=!rust||!S.limit_joints?.length;
 if(rust&&S.limit_joints?.length){
   const axis=$('limit-axis'), prev=axis.value;
   axis.replaceChildren(...S.limit_joints.map(j=>new Option(
     [j.id,...j.followers].join(' + ')+(j.type==='slide'?' · 平移':' · 转动'),j.id)));
   if(S.limit_joints.some(j=>j.id===prev)) axis.value=prev;
   axis.onchange();
 }
 $('law').value=S.response?.cone==='pyramid'?'pyramid':S.response?.time_constant?'relax':S.response?'soft':'rigid';
 $('law').onchange();
 $('tau').value=S.response?.cone==='pyramid'?'pyramid':S.response?.time_constant??0.02;
 $('ratio').value=S.response?.damping_ratio??1;
 $('stiffness').value=S.response?.stiffness??10000;
 $('damping').value=S.response?.damping??100;
 $('title').textContent=S.name;$('status').textContent=rust?'● Rust 原生':'● MuJoCo 参考';
 for(const option of $('download').options){
  option.hidden=rust?['world.xml','paired.json','rust.json','warp.json'].includes(option.value):['physics.json','trajectory.h5'].includes(option.value)
 }
 for(const option of $('backend').options)option.hidden=(rust&&['rust','warp'].includes(option.value))||(option.value.startsWith('cuda')&&!S.cuda_physics);
 if($('backend').value.startsWith('cuda')&&!S.cuda_physics){
   $('backend').value=rust?'contacts':'rust';$('backend').onchange();
 }
 if(rust&&!$('backend').dataset.initialized){$('backend').value='contacts';$('backend').dataset.initialized='1'}
 $('viewname').textContent=physical?(studioCamera?'RUST RGB':rust?'RUST':'MUJOCO'):'STUDIO';
 $('wp').disabled=!S.warp; $('source').textContent=S.meta.note;$('dims').textContent=' / '+S.nu+' DOF';$('count').textContent=S.bodies.length+' 个刚体';
 $('history').replaceChildren(...S.history.map((v,i)=>new Option('v'+(i+1),v,false,v===S.key)).reverse());
 $('joints').replaceChildren(...S.goals.map((v,i)=>{
 const l=el('label','J'+(i+1)),a=el('input'),out=el('output',num(v));
 a.type='range';[a.min,a.max]=S.limits[i];a.step=(a.max-a.min)<.2 ? .0001 : .001;a.value=v;
 a.disabled=i in (S.coupled||{});
 a.oninput=()=>{
   out.value=num(a.value);
   for(const [follower,parent] of Object.entries(S.coupled||{}))if(parent===i){
     const row=$('joints').children[follower];
     row.querySelector('input').value=a.value;row.querySelector('output').value=num(a.value);
   }
 };l.append(a,out);return l
 }));
 for(const id of ['apply','rua','start'])$(id).disabled=!S.nu;
 $('note').textContent=S.trace?.mode==='RUA'?'选中分支 / 预测最大关节误差':'';
 $('branches').replaceChildren(...(S.trace?.branches||[]).map((b,i)=>{
   const best=b.outcomes[b.selected],native=b.runtime==='rust';
   const r=el(native?'summary':'div');r.className='row';
   r.append(el('span',(native?'▸ ':'')+'轮 '+(i+1)),el('span','#'+(b.selected+1)+' / '+b.outcomes.length),el('span',num(best.score)));
   if(!native)return r;
   const panel=el('details');panel.append(r);
   const info=el('div');info.className='prediction';
   info.append(el('strong','Rust · '+b.workers+' 工作线程 · '+b.rollout_ms.toFixed(2)+' ms'),
     el('p','预测期间执行 '+b.steps_during_rollout+' / '+b.shared_prefix_steps+' 步 · 第 '+b.commit_tick+' 步提交'),
     el('p','第 '+best.tick+' 步预测末态 · 含共享前缀'));
   const table=el('table'),head=el('tr');
   for(const col of ['分支','误差','接触步','峰值冲量'])head.append(el('th',col));
   table.append(head);
   for(const o of b.outcomes){
     const row=el('tr');if(o.index===b.selected)row.className='chosen';
     for(const v of ['#'+(o.index+1),num(o.score),o.contact_steps,o.peak_impulse.toPrecision(3)])row.append(el('td',v));
     table.append(row)
   }
   info.append(table,el('p','冲量单位 N·s，选中分支峰值穿透 '+num(best.peak_depth*1000)+' mm。仅按关节误差选择。'));
   panel.append(info);return panel
 }));
 $('time').max=(S.trace?.frames.length||1)-1;
 $('play').disabled=$('time').disabled=!S.trace;
 $('mode').textContent=S.trace?S.trace.mode+(S.trace.mode==='Panda'?' · 抬升误差 (m)':' · 最大关节误差'):'仿真时间线';
 $('pass').textContent=S.trace?(S.trace.success?(S.trace.mode==='Panda'?'双指保持 · '+(S.trace.frames.at(-1).lift_m*1000).toFixed(1)+' mm':'连续 5 帧达标'):'未达标'):'';
 const data=S.trace?.frames.map(r=>r.error)||[],hi=Math.max(.01,...data);
 $('curve').setAttribute('d',data.map((v,i)=>(i?'L':'M')+600*i/(data.length-1)+' '+(51-50*v/hi)).join(' '));
 refreshScene();renderTree();job(S.job);seek(0);
 $('filter').value='';$('dt').textContent='Δt '+(S.dt*1000).toFixed(2)+' ms';
 $('pass').classList.toggle('fail',!!S.trace&&!S.trace.success);
 $('prev').disabled=$('next').disabled=!S.trace;
}
function seek(i){
 if(i!==0)clearMove(false);
 step=i;$('time').value=i;
 const row=S.trace?.frames[i];$('clock').textContent=num((row?.tick||0)*S.dt)+' s';$('steps').textContent=(row?.tick||0)+' 步';
 $('error').textContent=row?(row.lift_m!==undefined?(row.error*1000).toFixed(1)+' mm':num(row.error)+' rad'):'';
 if(row?.stage){
  const stage={sense:'定位',approach:'接近',descend:'下降',close:'夹持',lift:'抬升',hold:'保持'};
  $('mode').textContent=stage[row.stage]+' · 抬升误差';
  $('note').textContent=row.normal_n?
   '法向 '+row.normal_n.map(x=>x.toFixed(1)).join('/')+' N · 切向 '+row.shear_n.map(x=>x.toFixed(1)).join('/')+' N · 对中 '+(Math.hypot(...row.shift)*1000).toFixed(1)+' mm':
   '左右指受力 '+row.pad_n.map(x=>x.toFixed(2)).join(' / ')+' N · 抬升 '+(row.lift_m*1000).toFixed(1)+' mm';
 }
 $('cursor').setAttribute('d','M'+600*i/Math.max(1,+$('time').max)+' 0V52');
 draw()
}
async function draw(){
 axes();if(viewport&&loaded===S.key&&!physical){viewport.draw(step,cam);return}
 seq++;
 if(pending){queued=true;return}
 pending=true;const id=seq;
 try{
 const ratio=$('viewer').clientWidth/Math.max(1,$('viewer').clientHeight);
 const frame={key:S.key,step,camera:[...cam,ratio],studio:studioCamera,gpu:cameraGPU,quality};
 const draft=moveDraft;
 if(draft)$('commitMove').disabled=true;
 const r=draft?await viewPost('move_preview',{...frame,...draft}):
 await fetch('/frame?'+new URLSearchParams({key:S.key,step,az:cam[0],el:cam[1],dist:cam[2],studio:studioCamera,gpu:cameraGPU,quality,ratio}));
 if(draft&&!r.ok){
  if(id!==seq)return;
  const data=await r.json().catch(()=>({}));clearMove();throw Error(data.error||'位置验证失败')
 }
 if(!r.ok)throw Error(cameraGPU?'CUDA 渲染失败，请检查显存或切换 CPU':'渲染失败，请刷新场景');
 const url=URL.createObjectURL(await r.blob());
 if(id===seq){
  if(draft&&draft===moveDraft){$('commitMove').disabled=false;message('')}
  shown=frame;
  const old=$('render').src;$('render').src=url;if(old.startsWith('blob:'))URL.revokeObjectURL(old)}
 else URL.revokeObjectURL(url)
 }catch(e){pause();message(e.message)}
 finally{pending=false;if(queued){queued=false;draw()}}
}
function pause(){playing=false;$('play').innerHTML='<svg><use href="#play-icon"/></svg>'}
async function play(){
 if(!S.trace)return;
 if(playing){pause();return}
 if(step>=+$('time').max)step=0;
 playing=true;$('play').textContent='Ⅱ';
 while(playing&&step<+$('time').max){
 if(!pending)seek(step+1);
 await new Promise(r=>setTimeout(r,45))
 }
 pause()
}
$('play').onclick=play;$('time').oninput=e=>{pause();seek(+e.target.value)};
let drag,moveDraft=null,shown=null;
function viewPost(op,p,key=S.key){
 return fetch('/action/'+op+'?key='+encodeURIComponent(key),{method:'POST',headers:{'X-Studio':S.nonce},body:JSON.stringify(p)})
}
function imageCoord(e){
 const img=$('render'),r=img.getBoundingClientRect();
 const scale=Math.min(r.width/img.naturalWidth,r.height/img.naturalHeight);
 const w=img.naturalWidth*scale,h=img.naturalHeight*scale;
 const uv=[.5+(e.clientX-r.left-r.width/2)/w,.5+(e.clientY-r.top-r.height/2)/h];
 return uv.every(v=>v>=0&&v<=1)?uv:null
}
function clearMove(redraw=true){
 if(!moveDraft)return;
 const original=S.bodies.find(b=>b.id===moveDraft.body);
 if(original&&selected?.body===original.id)document.querySelectorAll('#origin input').forEach((o,i)=>o.value=original.pos[i]);
 $('edit').inert=$('tree').inert=false;
 moveDraft=null;$('moveReview').hidden=true;
 if(redraw)draw()
}
function moveStatus(){
 $('moveReview').hidden=false;
 $('edit').inert=$('tree').inert=true;
 if(selected?.body===moveDraft.body)document.querySelectorAll('#origin input').forEach((o,i)=>o.value=+moveDraft.pos[i].toFixed(6));
 $('moveInfo').textContent=moveDraft.body+'   Δ '+moveDraft.delta.map(v=>(v*1000).toFixed(1)).join(' / ')+' mm';
 $('commitMove').disabled=true
}
async function pickAt(a,end,snap){
 if(!a.uv||!end||!shown||a.frame!==shown||pending||busy||shown.key!==S.key||shown.step!==step)return;
 const base=shown;
 if(moveDraft)return message('请先保存或放弃移动预览');
 busy=true;
 try{
  const r=await viewPost('pick',{...base,start:a.uv,end,axis:a.axis,snap});
  const hit=await r.json();
  if(!r.ok)throw Error(hit.error||'点选失败');
  if(base!==shown||pending||S.key!==base.key||step!==base.step)return;
  if(!hit.hit)return message('未命中物体');
  const body=S.bodies.find(b=>b.id===hit.body);
  const part=[...body.parts,...(body.visuals||[])].find(p=>p.id===hit.part);
  if(part){
   $('filter').value='';$('filter').dispatchEvent(new Event('input'));
   const btn=[...$('tree').querySelectorAll('button')].find(b=>b.dataset.owner===hit.body&&b.dataset.part===hit.part);
   if(btn){btn.parentElement.open=true;choose(body,part,btn);tab('edit');btn.scrollIntoView({block:'nearest'})}
  }
  const label=hit.body+' / '+hit.part+' · '+(hit.depth*1000).toFixed(1)+' mm';
  if(!a.move||hit.delta.every(v=>Math.abs(v)<1e-8))return message(label);
  if(!hit.movable)return message(label+' · 仅可在起始帧移动独立刚体');
  moveDraft={body:hit.body,delta:hit.delta,pos:hit.delta.map((v,i)=>v+body.pos[i])};
  moveStatus();draw()
 }catch(err){message(err.message,6000)}
 finally{busy=false}
}
$('cancelMove').onclick=()=>clearMove();
$('commitMove').onclick=()=>{if(moveDraft&&!busy&&!pending)action('move_body',moveDraft,'正在校验刚体位置…')};
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&!busy)clearMove()});
$('render').onpointerdown=e=>{
 if(!e.isPrimary||busy)return;
 pause();const mode=$('moveAxis').value;
 const move=S.runtime==='rust'&&mode!=='orbit'&&e.button===0&&!e.altKey;
 drag={x:e.clientX,y:e.clientY,cam:[...cam],uv:imageCoord(e),move,axis:move?mode:'screen',frame:shown,pointer:e.pointerId};
 e.target.setPointerCapture(e.pointerId)
};
$('render').onpointermove=e=>{
 if(!drag||drag.pointer!==e.pointerId)return;
 const x=e.clientX-drag.x,y=e.clientY-drag.y;
 if(Math.hypot(x,y)<3&&!drag.moved)return;
 drag.moved=true;
 if(drag.move){
  const mark=$('moveMark');mark.hidden=false;mark.style.left=e.clientX+'px';mark.style.top=e.clientY+'px';
  mark.textContent=drag.axis.toUpperCase()+(e.shiftKey?' · 10 mm':'');return
 }
 cam[0]=(drag.cam[0]-x*.55)%360;cam[1]=Math.min(0,Math.max(-89,drag.cam[1]-y*.35));draw()
};
$('render').onpointerup=e=>{
 if(!drag||drag.pointer!==e.pointerId)return;
 const a=drag;drag=null;$('moveMark').hidden=true;
 if(S.runtime==='rust'&&(a.move||!a.moved))pickAt(a,a.moved?imageCoord(e):a.uv,e.shiftKey)
};
$('render').onlostpointercapture=()=>{drag=null;$('moveMark').hidden=true};
$('render').onwheel=e=>{e.preventDefault();cam[2]=Math.min(6,Math.max(.25,cam[2]*Math.exp(e.deltaY*.001)));draw()};
$('reset').onclick=()=>{cam=[115,-26,1.92];draw()};
$('tablePick').onclick=()=>{
 if(!$('pickSeed').reportValidity())return;
 action('tabletop',{device:$('pickDevice').value,kind:$('pickShape').value,mode:$('gripMode').value,
  density:+$('pickDensity').value,seed:$('pickSeed').value===''?null:+$('pickSeed').value},'Rust · 深度定位与抓取仿真…');
};
$('armDemo').onclick=()=>action('arm_demo',{});
$('preset').onclick=()=>action('preset',{joints:+$('dof').value});
$('generate').onclick=()=>action('generate',{prompt:$('prompt').value},'EUA 正在设计并验证新场景…');
$('history').onchange=e=>action('restore',{revision:e.target.value});
$('save').onclick=()=>{
 if(selected?.visual){
  const rgba=$('color').value.slice(1).match(/../g).map(c=>parseInt(c,16)/255);
  rgba.push(selected.color[3]??1);
  const factor=+$('scale').value;
  const scale=Array.isArray(selected.scale)?selected.scale.map(x=>factor*x):selected.scale*factor;
  if(!Number.isFinite(factor)||factor<=0)return message('缩放倍数必须大于零');
  const value={rgba,scale,finish:$('finish').value,pos:[...$('position').querySelectorAll('input')].map(x=>+x.value)};
  return action('edit_batch',{ops:[{op:'visual',body:selected.body,part:selected.id,value}]});
 }
 return action('edit',{id:selected.id,finish:$('finish').value,pos:[...$('position').querySelectorAll('input')].map(x=>+x.value),origin:[...$('origin').querySelectorAll('input')].map(x=>+x.value),scale:+$('scale').value,density:+$('density').value,color:$('color').value,friction:+$('friction').value});
};
$('apply').onclick=()=>action('goal',{goal:[...$('joints').querySelectorAll('input')].map(x=>+x.value)});
$('limit-mode').onchange=()=>{$('limit-params').hidden=$('limit-mode').value!=='soft'};
$('limit-axis').onchange=()=>{
 const params=S.limit_joints.find(j=>j.id===$('limit-axis').value).response;
 $('limit-mode').value=params?'soft':'hard';
 $('limit-mode').onchange();
 $('limit-tau').min=2*S.dt;
 $('limit-tau').value=params?.time_constant??Math.max(.02,2*S.dt);
 $('limit-ratio').value=params?.damping_ratio??1;
};
$('save-limit').onclick=()=>{
 const soft=$('limit-mode').value==='soft', tau=$('limit-tau'), ratio=$('limit-ratio');
 if(soft&&(!tau.reportValidity()||!ratio.reportValidity())) return;
 action('limit_response',{id:$('limit-axis').value,response:soft?{
   time_constant:tau.valueAsNumber,damping_ratio:ratio.valueAsNumber}:null});
};
$('law').onchange=()=>{
 $('coefficients').hidden=$('law').value!=='soft';
 $('relaxation').hidden=!['relax','pyramid'].includes($('law').value);
};
$('save-response').onclick=()=>{
 const k=$('stiffness').valueAsNumber,d=$('damping').valueAsNumber,soft=$('law').value==='soft';
 if(['relax','pyramid'].includes($('law').value)){
   const time_constant=$('tau').valueAsNumber,damping_ratio=$('ratio').valueAsNumber;
   if(!(time_constant>0&&damping_ratio>=.5))return message('请检查时间常数与阻尼比');
   const response={time_constant,damping_ratio};
   if($('law').value==='pyramid')response.cone='pyramid';
   return action('response',{response})
 }
 if(soft&&(!(k>0)||!(d>=0)))return message('请输入正刚度和非负阻尼');
 action('response',{response:soft?{stiffness:k,damping:d}:null})
};
$('rua').onclick=()=>action('rua',{},'RUA 正在评估候选动作…');
$('import').onclick=()=>$('upload').click();
$('upload').onchange=async e=>{
 const file=e.target.files[0];if(!file)return;e.target.value='';
 if(file.size>3000000)return message('场景或网格过大');
 try{const fmt=file.name.toLowerCase().split('.').pop();if(['stl','obj'].includes(fmt))await action(fmt,file);else await action('json',JSON.parse(await file.text()))}
 catch(e){message('文件解析失败：'+e.message)}
};
async function downloadPart(format){
 if(selected?.visual)return message('请导出场景 JSON 以保留外观模型');
 if(busy||!selected)return;
 if(!$('draft').hidden)return message('请先保存编辑再导出零件');
 busy=true;
 try{
  const body=JSON.stringify({id:selected.id,body:selected.body,format});
  const r=await fetch('/action/export_mesh?key='+encodeURIComponent(S.key),{method:'POST',headers:{'X-Studio':S.nonce},body});
  if(!r.ok)throw Error((await r.json()).error||r.statusText);
  const a=el('a');a.href=URL.createObjectURL(await r.blob());
  a.download=selected.id.replace(/[^A-Za-z0-9_-]/g,'_')+'.'+format;
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  message('导出已保存的零件 · 刚体局部坐标（米）');
 }catch(e){message(e.message)}finally{busy=false}
}
async function downloadTrajectory(){
 if(!S.trace)return message('请先执行 RUA 或策略回放');
 if(busy)return;
 const key=S.key;busy=true;message('正在重放动作并校验传感器数据…',0);
 try{
  const r=await fetch('/action/dataset?key='+key,{method:'POST',headers:{'X-Studio':S.nonce},body:JSON.stringify({gpu:cameraGPU,quality})});
  if(!r.ok)throw Error((await r.json()).error||r.statusText);
  const link=el('a');link.href=URL.createObjectURL(await r.blob());link.download=key+'.h5';
  link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  message('轨迹重放验证通过，已提交下载');
 }catch(e){message(e.message)}finally{busy=false}
}
$('download').onchange=e=>{let name=e.target.value;e.target.value='';if(name.startsWith('part.'))return downloadPart(name.slice(5));if(name==='trajectory.h5')return downloadTrajectory();if((name==='policy.pt'||name==='report.json')&&!S.trained)return message('当前版本没有策略');if(['warp.json','rust.json','paired.json'].includes(name)&&!S.paired)return message('当前版本还没有双后端复测');if(name==='trace.json'&&!S.trace)return message('请先执行一次仿真');if(name==='policy.pt')name='policy';if(name)location.href='/file/'+name+'?key='+S.key};
$('backend').onchange=()=>{
 $('curriculum').disabled=['rust','warp'].includes($('backend').value);
 const warp=$('backend').value==='warp';
 const cuda=$('backend').value.startsWith('cuda');
 $('algo').querySelector('[value=rust_ppo_cuda]').hidden=!cuda;
 if(!cuda&&$('algo').value==='rust_ppo_cuda')$('algo').value='rust_ppo';
 $('worlds').max=cuda?4096:warp?1024:256;
 $('worlds').value=cuda?1024:warp?128:S.default_worlds;
 $('algo').onchange()
};
$('algo').onchange=()=>$('updates').value=$('algo').value==='bc'?20:($('backend').value==='warp'?60:240);
$('start').onclick=()=>action('train',{curriculum:!$('curriculum').disabled&&$('curriculum').value==='on',backend:$('backend').value,worlds:+$('worlds').value,mode:$('algo').value,updates:+$('updates').value},'正在提交训练…');
$('stop').onclick=()=>action('stop');
$('policy').onclick=()=>action('policy',{},'正在回放策略…');
function job(j){
 const running=j?.status==='running',area=$('progress');area.replaceChildren();
 $('start').disabled=running||!S.nu;$('stop').hidden=!running;
 if(!j || !j.report || j.version!==S.key)S.paired=false;
 if(j){
 const tag='v'+(S.history.indexOf(j.version)+1)+' · ';
 if(running){
 const bar=el('progress');bar.max=j.total||1;if(j.done)bar.value=j.done;
 area.append(el('p',tag+(j.done?'更新 '+j.done+' / '+j.total+' · 平均奖励 '+num(j.reward):'正在启动训练…')),bar)
 }else if(j.report){
 const r=j.report;if(r.physics==='emb-cuda')area.append(el('p','Rust CUDA · '+r.physics_device+(r.contacts?' · 接触':' · 无接触')+(r.exchange==='horizon'?(r.tracking_transfer?.mode==='cuda_resident_ppo'?' · GPU 常驻训练':r.optimizer_device==='cuda'?' · GPU 推理与更新':' · GPU 推理 / CPU 更新'):r.exchange==='resident'?' · 显存交互':r.exchange==='host'?' · 主机交互':'')));area.append(el('p',tag+r.algorithm.toUpperCase()+' · '+r.after.held5+'/'+r.eval_worlds+' 达标 · MAE '+num(r.after.mae)));
 if(r.runner==='emb.ppo.cpu.v1')area.append(el('p','Rust CPU · '+r.workers+' 个工作线程 · '+r.worlds+' 个世界'));
 if(r.curriculum){const c=r.curriculum;area.append(el('p','课程等级 '+c.levels.join(' / ')+'（最高 8）'),el('p','驱动扰动 · '+c.stress_after.held5+'/'+r.eval_worlds+' 达标 · MAE '+num(c.stress_after.mae)))}
 if(j.version===S.key)S.paired=!!r.paired;
 if(r.paired){
 const p=r.paired;
 area.append(el('p','同策略复测 · Rust '+p.rust.held5+' / Warp '+p.warp.held5+' 达标'),el('p','判定分歧 '+p.disagree.length+' 组 · 最大归一化末态差 '+num(p.max_delta)))
 }
 if(j.version===S.key)S.trained=true
 }else area.append(el('p',tag+'已停止或运行失败，请查看训练日志。'))
 }
 $('policy').disabled=!S.trained;
}
let resizing;
window.onresize=()=>{clearTimeout(resizing);resizing=setTimeout(()=>{if(S)draw()},200)};
api('/state').then(setState).catch(e=>message(e.message,0));
setInterval(async()=>{if(S&&!busy)try{job((await api('/job')).job)}catch{$('status').textContent='服务断开'}},2500);

const compact=matchMedia('(max-width:1040px)');
function layout(){
 document.body.classList.toggle('fold',compact.matches);
 if(S){$('viewname').textContent=S.runtime==='rust'?(studioCamera?'RUST RGB':'RUST'):'MUJOCO';draw()}
}
compact.onchange=layout;layout();
$('side').onclick=()=>{document.body.classList.remove('focus');document.body.classList.toggle('fold');draw()};
$('focus').onclick=()=>{document.body.classList.toggle('focus');draw()};
document.addEventListener('keydown',e=>{if(e.key==='Escape'){document.body.classList.remove('focus');layout()}});
$('filter').oninput=()=>{
 const q=$('filter').value.trim().toLowerCase();
 for(const item of $('tree').children){item.hidden=!item.textContent.toLowerCase().includes(q);if(q&&!item.hidden)item.open=true}
};
$('raw').onclick=()=>{$('raw').classList.toggle('on',$('render').classList.toggle('raw'))};
function axes(){
 const a=cam[0]*Math.PI/180,b=cam[1]*Math.PI/180;
 const vectors=[[Math.sin(a),Math.cos(a)*Math.sin(b)],[-Math.cos(a),Math.sin(a)*Math.sin(b)],[0,-Math.cos(b)]];
 $('triad').innerHTML=vectors.map(([x,y],i)=>{
 const color=['#df857e','#96c38d','#81b3fb'][i];
 return '<path d="M34 34l'+x*21+' '+y*21+'" stroke="'+color+'"/><text text-anchor="middle" x="'+(34+x*28)+'" y="'+(38+y*28)+'" fill="'+color+'">'+'XYZ'[i]+'</text>'
 }).join('');
 $('angle').textContent='AZ '+Math.round(cam[0])+'°   EL '+Math.round(cam[1])+'°';
}
for(const b of document.querySelectorAll('[data-view]'))b.onclick=()=>{
 cam=b.dataset.view.split(',').map(Number);draw()
};
$('reset').onclick=()=>{cam=[115,-26,1.92];draw()};
$('prev').onclick=()=>{pause();seek(Math.max(0,step-1))};
$('next').onclick=()=>{pause();seek(Math.min(S.trace.frames.length-1,step+1))};

let viewport,loaded=null,attempt=0,physical=false,studioCamera=false,cameraGPU=false,quality=false;
function fallback(){
 physical=true;$('modelview').hidden=true;$('render').hidden=false;$('physics').classList.add('on');
 $('physics').textContent=S?.runtime==='rust'?'Rust':'MuJoCo';$('lights').disabled=$('gridbtn').disabled=true;
 if(S){$('viewname').textContent=S.runtime==='rust'?(studioCamera?'RUST RGB':'RUST'):'MUJOCO';draw()}
}
function clearPreview(){
 viewport?.clear();
 if(selected){
  const p=selected;
  $('scale').value=1;$('color').value=paint(p.color);
  document.querySelectorAll('#position input').forEach((o,i)=>o.value=p.pos[i]);
  const body=S.bodies.find(b=>b.id===p.body);
  if(body)document.querySelectorAll('#origin input').forEach((o,i)=>o.value=body.pos[i]);
  $('finish').value=p.finish||'auto'
 }
 $('draft').hidden=true
}
async function refreshScene(){
 const token=++attempt;
 loaded=null;
 if(!viewport)return fallback();
 try{
  const info=await api('/visual?key='+S.key);
  if(token!==attempt)return;
  if(info.native)return fallback();
  viewport.load(info);loaded=S.key;
  for(const b of info.scene.bodies)for(const p of b.parts){
   const item=S.bodies.find(x=>x.id===b.id)?.parts.find(t=>t.id===p.id);
   if(item)item.finish=p.finish||'auto'
  }
  $('finish').value=selected?.finish||'auto';$('draft').hidden=true;
  viewMode()
 }catch(e){console.error(e);fallback()}
}
function viewMode(){
 if(!loaded||!viewport)return;
 $('modelview').hidden=physical;$('render').hidden=!physical;
 $('physics').classList.toggle('on',physical&&!studioCamera);
 $('rustCamera').classList.toggle('on',physical&&studioCamera);
 $('physics').textContent=physical?(S.runtime==='rust'?'Rust':'MuJoCo'):'材质视图';
 $('lights').disabled=$('gridbtn').disabled=physical;
 $('raw').hidden=!physical;
 $('viewname').textContent=physical?(studioCamera?'RUST RGB':S.runtime==='rust'?'RUST':'MUJOCO'):'STUDIO';
 draw()
}
try{
 if(typeof createViewport==='function')viewport=createViewport($('modelview'),{
  pause,failed:fallback,
  pick:id=>document.querySelectorAll('#tree button').forEach(b=>{if(b.dataset.part===id){b.parentElement.open=true;b.click()}}),
  clear:clearPreview,
  orbit:(base,x,y)=>{cam[0]=(base[0]-x*.55)%360;cam[1]=Math.min(0,Math.max(-89,base[1]-y*.35));draw()},
  zoom:dy=>{cam[2]=Math.min(6,Math.max(.25,cam[2]*Math.exp(dy*.001)));draw()},
  move:(v,free)=>{tab('edit');const b=S.bodies.find(o=>o.id===selected.body);document.querySelectorAll(free?'#origin input':'#position input').forEach((o,i)=>o.value=+(v[i]+(free?b.pos[i]:0)).toFixed(6));$('draft').hidden=false}
 })
}catch(e){console.warn(e);fallback()}
$('quality').onclick=()=>{
 pause();quality=!quality;
 $('quality').classList.toggle('on',quality);
 $('quality').setAttribute('aria-pressed',String(quality));
 if(!studioCamera)$('rustCamera').click();else draw()
};
$('cameraGPU').onclick=()=>{
 pause();cameraGPU=!cameraGPU;
 $('cameraGPU').textContent=cameraGPU?'CUDA':'CPU';
 $('cameraGPU').classList.toggle('on',cameraGPU);
 $('cameraGPU').setAttribute('aria-pressed',String(cameraGPU));
 if(!physical)$('rustCamera').click();else draw()
};
$('rustCamera').onclick=()=>{
 pause();studioCamera=!studioCamera;physical=studioCamera||!loaded;
 if(!loaded){$('rustCamera').classList.toggle('on',studioCamera);$('viewname').textContent=studioCamera?'RUST RGB':'RUST';draw()}else viewMode()
};
$('physics').onclick=()=>{if(!loaded)return message('当前仅支持物理视图');physical=studioCamera||!physical;studioCamera=false;viewMode()};
$('lights').oninput=e=>viewport?.lighting(+e.target.value);
$('gridbtn').onclick=()=>viewport?.grid($('gridbtn').classList.toggle('on'));
$('discard').onclick=clearPreview;
$('edit').addEventListener('input',e=>{
 if(!viewport||!loaded||physical||!selected||!e.target.closest('#position,#origin,#color,#scale,#finish'))return;
 viewport.select(selected.id);
 viewport.preview([...document.querySelectorAll('#position input')].map(o=>+o.value),+$('scale').value,$('color').value,$('finish').value,[...document.querySelectorAll('#origin input')].map((o,i)=>+o.value-S.bodies.find(b=>b.id===selected.body).pos[i]));
 $('draft').hidden=false
});
