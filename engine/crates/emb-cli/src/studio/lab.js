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

window.addEventListener('scene-loaded',()=>{el('lab').hidden=!S.desktop;displayLab()});
window.addEventListener('studio-ready',()=>{if(S.desktop)updateLab()});
