'use strict';
const $=id=>document.getElementById(id), el=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n};
let S,selected,step=0,playing=false,busy=false,seq=0,msgTimer,cam=[115,-26,1.64],pending=false,queued=false;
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
 busy=true;pause();message(note,0);
 try{
 const state=await api('/action/'+op+'?key='+S.key,{method:'POST',headers:{'X-Studio':S.nonce},body:p instanceof File?p:JSON.stringify(p)});
 setState(state);message('');
 if(op==='rua'||op==='policy')play()
 }catch(e){message(e.message,8000)}
 finally{busy=false}
}
function tab(panel){
 for(const b of document.querySelectorAll('nav button')){
 const on=b.dataset.panel===panel;b.classList.toggle('active',on);$(b.dataset.panel).hidden=!on
 }}
for(const b of document.querySelectorAll('nav button'))b.onclick=()=>tab(b.dataset.panel);
function choose(b,p,btn){
 selected=p;
 document.querySelectorAll('#tree button').forEach(x=>x.classList.toggle('chosen',btn===x));
 $('part').textContent=p.id;$('body').textContent=b.id+' · '+p.kind+' · 刚体质量 '+num(b.mass)+' kg';
 $('color').value=paint(p.color);$('scale').value=1;$('density').value=p.density;$('friction').value=p.friction;
 for(const [key,vec] of [['position',p.pos],['origin',b.pos]])$(key).replaceChildren(...vec.map((v,i)=>{
 const label=el('label','XYZ'[i]),input=el('input');input.type='number';input.step=.01;input.value=v;label.append(input);return label
 }))
}
function renderTree(){
 $('tree').replaceChildren();let first;
 for(const b of S.bodies){
 const row=el('details'),summary=el('summary',b.id);summary.append(el('span',b.joint));row.append(summary);
 row.open=b.id==='axis2'||S.bodies.length<=3;
 for(const p of b.parts){
 const btn=el('button',p.id),dot=el('i');dot.style.background=paint(p.color);btn.prepend(dot);
 btn.onclick=()=>{choose(b,p,btn);tab('edit')};row.append(btn);
 if(p.id===selected?.id){first=[b,p,btn];row.open=true}
 else if(!first || (!selected&&p.id==='cover1'))first=[b,p,btn]
 }
 $('tree').append(row)
 }
 if(first)choose(...first)
}
function setState(state){
 pause();S=state;step=0;
 $('title').textContent=S.name;$('status').textContent='● 引擎在线';
 $('wp').disabled=!S.warp; $('source').textContent=S.meta.note;$('dims').textContent=' / '+S.nu+' DOF';$('count').textContent=S.bodies.length+' 个刚体';
 $('history').replaceChildren(...S.history.map((v,i)=>new Option('v'+(i+1),v,false,v===S.key)).reverse());
 $('joints').replaceChildren(...S.goals.map((v,i)=>{
 const l=el('label','J'+(i+1)),a=el('input'),out=el('output',num(v));
 a.type='range';[a.min,a.max]=S.limits[i];a.step=.01;a.value=v;a.oninput=()=>out.value=num(a.value);l.append(a,out);return l
 }));
 for(const id of ['apply','rua','start'])$(id).disabled=!S.nu;
 $('note').textContent=S.trace?.mode==='RUA'?'每轮选中分支 / 预测末端关节误差':'';
 $('branches').replaceChildren(...(S.trace?.branches||[]).map((b,i)=>{
 const r=el('div');r.className='row';r.append(el('span','轮 '+(i+1)),el('span','#'+(b.selected+1)+' / 8'),el('span',num(b.outcomes[b.selected].score)+' rad'));return r
 }));
 $('time').max=(S.trace?.frames.length||1)-1;
 $('play').disabled=$('time').disabled=!S.trace;
 $('mode').textContent=S.trace?S.trace.mode+' · 最大关节误差':'仿真时间线';
 $('pass').textContent=S.trace?(S.trace.success?'连续 5 帧达标':'未达标'):'';
 const data=S.trace?.frames.map(r=>r.error)||[],hi=Math.max(.01,...data);
 $('curve').setAttribute('d',data.map((v,i)=>(i?'L':'M')+600*i/(data.length-1)+' '+(51-50*v/hi)).join(' '));
 renderTree();job(S.job);seek(0)
}
function seek(i){
 step=i;$('time').value=i;
 const row=S.trace?.frames[i];$('clock').textContent=num((row?.tick||0)*S.dt)+' s';$('steps').textContent=(row?.tick||0)+' 步';
 $('error').textContent=row?num(row.error)+' rad':'';
 $('cursor').setAttribute('d','M'+600*i/Math.max(1,+$('time').max)+' 0V52');
 draw()
}
async function draw(){
 seq++;
 if(pending){queued=true;return}
 pending=true;const id=seq;
 try{
 const r=await fetch('/frame?'+new URLSearchParams({key:S.key,step,az:cam[0],el:cam[1],dist:cam[2],ratio:$('viewer').clientWidth/$('viewer').clientHeight}));
 if(!r.ok)throw Error('渲染失败，请刷新场景');
 const url=URL.createObjectURL(await r.blob());
 if(id===seq){const old=$('render').src;$('render').src=url;if(old.startsWith('blob:'))URL.revokeObjectURL(old)}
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
let drag;
$('render').onpointerdown=e=>{pause();drag=[e.clientX,e.clientY,...cam];e.target.setPointerCapture(e.pointerId)};
$('render').onpointermove=e=>{if(!drag)return;cam[0]=(drag[2]-(e.clientX-drag[0])*.55)%360;cam[1]=Math.min(0,Math.max(-89,drag[3]-(e.clientY-drag[1])*.35));draw()};
$('render').onlostpointercapture=()=>drag=null;
$('render').onwheel=e=>{e.preventDefault();cam[2]=Math.min(6,Math.max(.25,cam[2]*Math.exp(e.deltaY*.001)));draw()};
$('reset').onclick=()=>{cam=[115,-26,1.64];draw()};
$('preset').onclick=()=>action('preset',{joints:+$('dof').value});
$('generate').onclick=()=>action('generate',{prompt:$('prompt').value},'EUA 正在设计并验证新场景…');
$('history').onchange=e=>action('restore',{revision:e.target.value});
$('save').onclick=()=>action('edit',{id:selected.id,pos:[...$('position').querySelectorAll('input')].map(x=>+x.value),origin:[...$('origin').querySelectorAll('input')].map(x=>+x.value),scale:+$('scale').value,density:+$('density').value,color:$('color').value,friction:+$('friction').value});
$('apply').onclick=()=>action('goal',{goal:[...$('joints').querySelectorAll('input')].map(x=>+x.value)});
$('rua').onclick=()=>action('rua',{},'RUA 正在评估候选动作…');
$('import').onclick=()=>$('upload').click();
$('upload').onchange=async e=>{
 const file=e.target.files[0];if(!file)return;e.target.value='';
 if(file.size>3000000)return message('场景或网格过大');
 try{if(file.name.toLowerCase().endsWith('.stl'))await action('stl',file);else await action('json',JSON.parse(await file.text()))}
 catch(e){message('文件解析失败：'+e.message)}
};
$('download').onchange=e=>{const name=e.target.value;e.target.value='';if((name==='policy.pt'||name==='report.json')&&!S.trained)return message('当前版本没有策略');if(['warp.json','rust.json','paired.json'].includes(name)&&!S.paired)return message('当前版本还没有双后端复测');if(name==='trace.json'&&!S.trace)return message('请先执行一次仿真');if(name)location.href='/file/'+name+'?key='+S.key};
$('backend').onchange=$('algo').onchange=()=>$('updates').value=$('algo').value==='bc'?20:($('backend').value==='warp'?60:240);
$('start').onclick=()=>action('train',{backend:$('backend').value,mode:$('algo').value,updates:+$('updates').value},'正在提交训练…');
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
 const r=j.report;area.append(el('p',tag+r.algorithm.toUpperCase()+' · '+r.after.held5+'/'+r.eval_worlds+' 达标 · MAE '+num(r.after.mae)));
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
