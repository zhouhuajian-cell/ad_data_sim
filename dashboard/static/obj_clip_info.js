(function(){
'use strict';
const names={car:'轿车',suv:'SUV',truck:'卡车',pickup:'皮卡',van:'厢式车',bus:'客车',motorcycle:'摩托',bicycle:'自行车',pedestrian:'行人',rider:'骑行者'};
const speed=v=>Number.isFinite(v)?(v*3.6).toFixed(1)+' km/h':'—';
function targetId(o){return String(o.track_id??'').replace(/^(Vehicle|vehicle|Pedestrian|Rider):/,'').replace(/^synthetic_(\d+).*$/,(_,i)=>String(Number(i)+1));}
window.__objBoxLabel=function(o,detail=false){const b=o.box3d||{},id=targetId(o),v=o.speed_mps;return (o.class||o.kind||'target')+(id?' #'+id:'')+(detail&&Number.isFinite(b.x)?' '+b.x.toFixed(1)+'m':'')+(detail&&Number.isFinite(v)?' '+(v*3.6).toFixed(1)+'km/h':'');};
function infoDock(host,context){
 if(context==='planning')return host.closest('[data-scene-frame]')?.querySelector('[data-obj-info-slot]')||host;
 const dual=context==='workbench'?host.closest('#cpDualRow'):context==='fullscreen'?host.parentElement?.parentElement:null;
 if(!dual||!dual.parentElement)return host;
 // The workbench parent is a ROW containing both the comparison and parameters.
 // Reserve a COLUMN for telemetry + comparison; never add telemetry to that row.
 if(context==='workbench'&&!dual.parentElement.hasAttribute('data-obj-info-panel')){
  const previous=dual.previousElementSibling;
  const panel=document.createElement('div');panel.dataset.objInfoPanel='';
  panel.style.cssText='display:flex;flex-direction:column;flex:1 1 0%;width:0;min-width:0;min-height:0;overflow:hidden';
  dual.before(panel);
  if(previous?.hasAttribute('data-obj-info-slot'))panel.append(previous);
  panel.append(dual);
  // Override the old 100% height rule so the info row gets its own space.
  dual.style.setProperty('height','auto','important');
 }
 let slot=dual.previousElementSibling;
 if(!slot?.hasAttribute('data-obj-info-slot')){slot=document.createElement('div');slot.dataset.objInfoSlot='';slot.style.cssText='flex:0 0 auto;width:100%;min-width:0;box-sizing:border-box;background:#0a0e15';dual.before(slot);}
 slot.hidden=false;
 return slot;
}
function render(d){const original=d.container;if(!original)return;const host=infoDock(original,d.context);let hud=host.querySelector('[data-obj-clip-info]');if(String(d.module).toLowerCase()!=='obj'){hud?.remove();if(host.hasAttribute('data-obj-info-slot'))host.hidden=true;return;}const f=d.frame||{},t=f.telemetry||{},objects=f.objects||[];const usable=objects.filter(o=>o.in_front!==false),real=usable.filter(o=>o.source==='real'),syn=usable.filter(o=>o.source==='synthetic');const order=arr=>arr.slice().sort((a,b)=>Math.abs(a.box3d?.x||1e6)-Math.abs(b.box3d?.x||1e6)).slice(0,3);
 const lines=[{text:(t.clip||d.clip||'OBJ Clip')+' · '+(t.frame_index||d.index+1)+'/'+(t.frame_count||d.total||'—'),color:'#eef6ff',bold:true},{text:(t.camera||'相机未记录')+' · '+(Number.isFinite(t.time_s)?t.time_s.toFixed(2)+' s':f.stem||f.frame||''),color:'#a9bbd0'},{text:'自车 '+speed(t.ego_speed_mps)+' · '+(t.speed_source==='lidar_odometry'?'雷达估计':t.speed_source==='xml_pose_estimate'?'XML位姿估计':'速度未记录'),color:'#83d9ff'}];
 const add=(arr,label,color)=>{if(!arr.length){lines.push({text:label+'：无可用标注',color});return;}for(const o of order(arr)){let v=o.speed_mps;if(!Number.isFinite(v)&&o.source==='synthetic'&&o.velocity_frame==='first_lidar_world_xy'&&Array.isArray(o.velocity_mps)&&o.velocity_mps.length>=2&&o.velocity_mps.every(Number.isFinite))v=Math.hypot(...o.velocity_mps.slice(0,2));const id=targetId(o)||'—';lines.push({text:label+' #'+id+' '+(names[o.class]||o.class||'目标')+' '+speed(v),color});}if(arr.length>3)lines.push({text:label+'共 '+arr.length+' 个目标',color});};add(real,'真实','#70dba1');add(syn,'仿真','#ffcf76');if(real.length&&f.telemetry)lines.push({text:'真实速度：世界坐标标注轨迹估计',color:'#a9bbd0'});const tips=t.tips||[];if(tips.length)lines.push({text:'提示：'+tips[0],color:'#ced4dd'});if(!f.telemetry)lines.push({text:'历史任务未记录速度时显示—',color:'#a9bbd0'});
 const signature=JSON.stringify(lines);if(hud?.dataset.signature===signature)return;if(!hud){hud=document.createElement('div');hud.dataset.objClipInfo='';hud.style.cssText='position:relative;pointer-events:none;display:flex;flex-wrap:wrap;align-items:center;gap:2px 16px;box-sizing:border-box;width:100%;padding:7px 10px;max-width:100%;border:0;border-radius:0;background:transparent;font:13px/1.5 system-ui,Segoe UI,sans-serif';host.appendChild(hud);}hud.dataset.signature=signature;hud.replaceChildren(...lines.map(line=>{const e=document.createElement('span');e.textContent=line.text;e.style.cssText='flex:0 1 auto;min-width:0;max-width:100%;overflow-wrap:anywhere';e.style.color=line.color;if(line.bold)e.style.fontWeight='600';return e;}));hud.title='速度单位km/h。真实目标速度为世界坐标连续标注轨迹估计；未知值不会记为0。';}
window.__renderObjClipInfo=render;window.addEventListener('obj-clip-info',e=>render(e.detail||{}));
})();
