'use strict';
const el = id => document.getElementById(id);
let result, channels, view, device=0, raf;
function stop(){cancelAnimationFrame(raf);raf=null;el('play').textContent='播放'}
el('play').onclick=()=>{
 if(raf){stop();return}
 if(+el('cursor').value>=+el('cursor').max) el('cursor').value=0;
 const dt=result.states[0][0], start=performance.now()-Number(el('cursor').value)*dt*1000;
 el('play').textContent='暂停';
 function tick(t){
   el('cursor').value=Math.floor((t-start)/(dt*1000)); draw();
   if(+el('cursor').value>=+el('cursor').max){stop();return}
   raf=requestAnimationFrame(tick);
 }
 raf=requestAnimationFrame(tick);
};
function draw() {
  if (!result) return;
  const {series, index, kind} = channels[el('channel').selectedIndex];
  const y = series.map(r => r[kind][index]);
  const lo = Math.min(...y), hi = Math.max(...y), i = +el('cursor').value;
  view.seek(i);
  const ctx = el('chart').getContext('2d');
  ctx.clearRect(0,0,960,500);
  ctx.setTransform(1,0,0,1,0,0);
  ctx.font = '24px monospace';
  for(let j=0;j<=5;j++){
    const p=24+j*40;
    ctx.fillStyle='#263443'; ctx.fillRect(140,p,780,1);
    ctx.fillStyle='#aabccc'; ctx.fillText((hi-(hi-lo)*j/5).toPrecision(4),10,p+5);
  }
  const X = k => 140+780*k/Math.max(1,y.length-1);
  const Y = v => hi===lo?124:24+200*(hi-v)/(hi-lo);
  ctx.beginPath(); ctx.strokeStyle='#70dbc1'; ctx.lineWidth=3;
  y.forEach((v,k)=>ctx.lineTo(X(k),Y(v))); ctx.stroke();
  ctx.fillStyle='#ffcf7b'; ctx.fillRect(X(i),15,2,222);
  el('reading').textContent = 't = '+series[i][0].toFixed(5)+' s     '+y[i].toPrecision(7);
}
async function run(){
  el('run').disabled=true; el('save').disabled=true; el('status').textContent='计算中…';
  stop(); el('play').disabled=true;el('engine').textContent='—';
  view?.load({poses:[]});
  result=null; el('channel').replaceChildren(); el('reading').textContent='';
  el('chart').getContext('2d').clearRect(0,0,960,500);
  try{
    if(!view)view=makeViewport(el('scene'));
    const input={backend:el('backend').value,device,worlds:+el('worlds').value,lane:+el('lane').value,spread:+el('spread').value/100,xml:el('xml').value,control:JSON.parse(el('u').value),steps:+el('steps').value};
    const r=await fetch('/core2',{method:'POST',headers:{'X-Emb-Studio':'1','Content-Type':'application/json'},body:JSON.stringify(input)});
    if(!r.ok) throw Error(await r.text());
    result=await r.json(); result.input=input;view.load(result);el('play').disabled=false;
    el('engine').textContent=result.device+'  /  '+result.worlds+' × '+input.steps; channels=[];
    for(const [series,kind,label] of [[result.states,1,'qpos'],[result.states,2,'qvel'],[result.sensors,1,'sensor']]){
      series[0][kind].forEach((_,index)=>{
        channels.push({series,kind,index});
        el('channel').add(new Option(label+' ['+index+']'+(label==='sensor'?' '+result.channels[index].join(' '):'')));
      });
    }
    el('cursor').max=input.steps-1; el('cursor').value=input.steps-1;
    el('status').textContent=input.steps+' 步完成。传感器在步进前采样，状态在步进后记录。';
    el('save').disabled=false; draw();
  }catch(e){el('status').textContent=e.message}
  finally{el('run').disabled=false}
}
el('save').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(result)],{type:'application/json'}));
  a.download='core2-trace.json'; a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
el('run').onclick=run; el('channel').onchange=draw; el('cursor').oninput=draw;
Promise.all([fetch('/core2.xml').then(r=>r.text()),fetch('/core2/config').then(r=>r.json())])
.then(([text,c])=>{
  el('xml').value=text;el('legacy').hidden=!c.legacy;
  if(c.device!=null){device=c.device;el('backend').value='cuda'}
  if(!c.legacy)el('u').value=JSON.stringify(Array(c.controls).fill(0));
  return run()
}).catch(e=>el('status').textContent=e.message);
