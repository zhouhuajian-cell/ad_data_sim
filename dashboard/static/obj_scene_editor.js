(function(){
'use strict';
function init(){
 const host=document.getElementById('objPlacementEditor');if(!host||host.dataset.ready)return;
 host.dataset.ready='1';
 host.innerHTML='<div style="display:flex;gap:8px;margin:12px 0;flex-wrap:wrap"><button type="button" id="placementAdd">添加所选素材</button><button type="button" id="placementScene">加载场景</button><button type="button" id="placementRecommend">推荐路线</button></div><div id="placementWorkspace" data-placement-workspace style="background:#17212d;padding:8px;overflow:auto"><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0"><button type="button" id="placementTimeline">预览全轨迹</button><button type="button" id="placementPlay" disabled>播放</button><button type="button" id="placementEdit">返回摆放</button><label style="display:inline-flex;align-items:center;gap:6px;font-size:12px;white-space:nowrap"><input type="checkbox" id="placementFollow" style="width:16px!important;height:16px!important;min-height:16px!important;padding:0!important;margin:0!important" checked>跟随自车</label><span id="placementEgoSpeed" style="font-size:13px;color:#91d9ff" title="预览全轨迹后显示雷达里程计估计速度">自车速度 —</span><span id="placementClock" style="font-size:12px"></span></div><input id="placementSeek" type="range" min="0" max="0" value="0" disabled style="width:100%;height:20px!important;min-height:20px!important;padding:0!important;margin:4px 0;background:transparent;border:0"><div style="font-size:12px;color:#9fbdcd">彩色：仿真规划线 ｜ 绿色：真实标注轨迹 ｜ 蓝色实线：自车轨迹 ｜ 红色：碰撞</div><div data-placement-grid style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px"><div><div style="color:#cfe5ff;font-size:14px">BEV 俯视</div><div id="placementBev3d"></div></div><div style="display:flex;flex-direction:column"><div style="flex:1;display:flex;align-items:center"><div data-scene-frame style="width:100%;min-width:0"><div data-obj-info-slot></div><div id="placementViewport" style="position:relative;width:100%;overflow:hidden;touch-action:none;border:1px solid #334155"><div id="placementViewTransform" style="position:relative;width:100%;transform-origin:0 0"><canvas id="placementCanvas" style="display:none;width:100%;height:auto;touch-action:none;border:0"></canvas></div></div></div></div></div></div><div id="placementEvents" style="max-height:100px;overflow:auto;font-size:12px"></div></div><div id="placementRows"></div><div id="placementMsg" role="status"></div>';

 const rows=host.querySelector('#placementRows'),canvas=host.querySelector('#placementCanvas'),ctx=canvas.getContext('2d'),msg=host.querySelector('#placementMsg');
 let items=[],scene=null,img=null,selected=-1,drag=null,bev=null,bevUpdating=false,revision=0,clipPreview=null,frameSeq=0,playSeq=0,currentFrame=0;
 host.insertBefore(rows,host.querySelector('#placementWorkspace'));
 const sceneActions=document.createElement('div');sceneActions.id='placementSceneActions';sceneActions.style.cssText='display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:4px 0 10px';sceneActions.append(host.querySelector('#placementScene'),host.querySelector('#placementRecommend'));const recommendPanel=document.createElement('div');recommendPanel.id='placementRecommendResults';recommendPanel.setAttribute('role','status');recommendPanel.style.cssText='font-size:13px;line-height:1.6;max-height:180px;overflow:auto';host.querySelector('#placementWorkspace').prepend(sceneActions,recommendPanel);
 window.installObjWorkspaceControls(host.querySelector('#placementWorkspace'));

 const frameCache=new Map(),frameData=new Map();
 const viewport=host.querySelector('#placementViewport'),viewLayer=host.querySelector('#placementViewTransform');
 const effectButton=document.createElement('button');
 effectButton.type='button';effectButton.textContent='正式效果预览 · 首帧';
 sceneActions.appendChild(effectButton);
 const effectImage=document.createElement('img');
 effectImage.alt='正式渲染首帧';
 effectImage.style.cssText='position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#17212d;z-index:5;pointer-events:none';
 effectImage.hidden=true;viewLayer.appendChild(effectImage);
 let effectRequest=0;
 function clearEffect(){effectRequest++;effectImage.hidden=true;effectImage.removeAttribute('src');effectButton.disabled=false;}
 effectButton.onclick=async()=>{
  exitPreview();
  const token=++effectRequest;
  effectButton.disabled=true;
  try{
   const path=window.__objReferenceClip?.();
   if(!path||!window.__objRenderSettings)throw Error('请先加载当前数据路径的场景');
   const request=Object.assign(window.__objRenderSettings(),{path,require_lidar_motion:true,preview_first_frame:true});
   const stillCurrent=()=>token===effectRequest&&path===window.__objReferenceClip?.();
   msg.textContent='正式首帧正在排队，使用与整段渲染相同的配置…';
   const response=await fetch('/api/taskclip/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
   const job=await response.json();
   if(!response.ok||!job.ok)throw Error(job.error||'提交正式预览失败');
   window.__syncGndTasks?.();
   for(let attempt=0;attempt<120&&stillCurrent();attempt++){
    const stateResponse=await fetch('/api/taskclip/status?job='+encodeURIComponent(job.job),{cache:'no-store'});
    const state=await stateResponse.json();
    if(!stateResponse.ok||state.state==='failed')throw Error(state.error||'正式预览渲染失败');
    if(state.state==='done'){
     const url='/api/render_job_image?job='+encodeURIComponent(job.job)+'&name='+encodeURIComponent(job.first+'_obj.jpg');
     const image=new Image();image.src=url;await image.decode();
     if(!stillCurrent())return;
     effectImage.src=url;effectImage.hidden=false;resetView();
     msg.textContent='正式首帧 · '+job.job+' · 返回摆放可继续编辑';
     return;
    }
    await new Promise(resolve=>setTimeout(resolve,3000));
   }
   if(stillCurrent())msg.textContent='预览仍在渲染，可在任务记录查看 '+job.job;
  }catch(e){if(token===effectRequest)msg.textContent=e.message;}
  finally{if(token===effectRequest)effectButton.disabled=false;}
 };
 document.getElementById('objClipTask')?.addEventListener('input',e=>{
  if(e.target.id?.startsWith('objClip'))clearEffect();
 });
 let viewScale=1,viewX=0,viewY=0,viewDrag=null;
 function applyView(){const w=viewport.clientWidth,h=viewport.clientHeight;viewX=Math.max(w*(1-viewScale),Math.min(0,viewX));viewY=Math.max(h*(1-viewScale),Math.min(0,viewY));viewLayer.style.transform='translate('+viewX+'px,'+viewY+'px) scale('+viewScale+')';viewport.style.cursor=viewDrag?'grabbing':viewScale>1?'grab':'default';}
 function resetView(){viewScale=1;viewX=viewY=0;applyView();}
 viewport.addEventListener('wheel',e=>{if(!scene)return;e.preventDefault();const r=viewport.getBoundingClientRect(),x=e.clientX-r.left-viewport.clientLeft,y=e.clientY-r.top-viewport.clientTop,next=Math.max(1,Math.min(12,viewScale*Math.exp(-e.deltaY*.0015))),ratio=next/viewScale;viewX=x-(x-viewX)*ratio;viewY=y-(y-viewY)*ratio;viewScale=next;applyView();},{passive:false});
 viewport.addEventListener('pointerdown',e=>{if(!scene||e.button!==0||!(clipPreview||viewScale>1))return;e.preventDefault();e.stopPropagation();viewDrag={id:e.pointerId,x:e.clientX,y:e.clientY,panX:viewX,panY:viewY};viewport.setPointerCapture(e.pointerId);applyView();},true);
 viewport.addEventListener('pointermove',e=>{if(!viewDrag||e.pointerId!==viewDrag.id)return;e.preventDefault();e.stopPropagation();viewX=viewDrag.panX+e.clientX-viewDrag.x;viewY=viewDrag.panY+e.clientY-viewDrag.y;applyView();},true);
 function endViewDrag(e){if(!viewDrag||e.pointerId!==viewDrag.id)return;e.stopPropagation();viewDrag=null;applyView();}
 viewport.addEventListener('pointerup',endViewDrag,true);viewport.addEventListener('pointercancel',endViewDrag,true);viewport.addEventListener('lostpointercapture',endViewDrag,true);
 viewport.addEventListener('dblclick',e=>{e.preventDefault();e.stopPropagation();resetView();});
 if(window.ResizeObserver)new ResizeObserver(applyView).observe(viewport);
 function anchorRoute(o){if(!Array.isArray(o.route)||!o.route.length||!Array.isArray(o.route[0]))return;const dx=Number(o.x)-Number(o.route[0][0]),dy=Number(o.y)-Number(o.route[0][1]);if(Number.isFinite(dx)&&Number.isFinite(dy))o.route=o.route.map(p=>[p[0]+dx,p[1]+dy]);}
 function transformPlacement(o,patch){if(patch.yaw!==undefined)o.route_reference='world';const x=o.x,y=o.y,yaw=o.yaw,dx=(patch.x??x)-x,dy=(patch.y??y)-y,angle=((patch.yaw??yaw)-yaw)*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle);anchorRoute(o);if(o.route?.length)o.route=o.route.map(p=>[x+dx+(p[0]-x)*c-(p[1]-y)*s,y+dy+(p[0]-x)*s+(p[1]-y)*c]);Object.assign(o,patch);}
 const key='psim.obj.placements.v1';try{items=JSON.parse(localStorage.getItem(key)||'[]').slice(0,6)}catch(e){}
 items.forEach(o=>{if(!o.route_reference)o.route_reference=o.route?.length||Math.abs(o.yaw||0)>1?'world':'road';anchorRoute(o);if(!o.speed_mode){o.speed_mode='relative';o.speed=0;}});
 function applyMotionGroup(item, asset){
  item.motion_group=asset.motion_group;
  if(item.motion_group==='static'){
   Object.assign(item,{speed:0,speed_mode:'absolute',route_reference:'world'});
   delete item.route;
  }
 }
 const save=()=>{exitPreview();revision++;localStorage.setItem(key,JSON.stringify(items));};
 window.__objReferenceClip=()=>scene?.path===document.getElementById('objClipPath').value?(scene?.reference_clip||scene?.path||''):'';
 window.__objPlacements=function(){
  if(document.getElementById('objClipAssetMode').value!=='placements')return null;
  if(!items.length)throw Error('请先添加目标');
  if(!scene||scene.path!==document.getElementById('objClipPath').value)throw Error('请为当前数据路径加载场景');
  items.forEach(anchorRoute);return items.map(o=>({uid:o.uid,x:o.x,y:o.y,yaw:o.yaw,speed:o.speed,speed_mode:o.speed_mode||'absolute',route_reference:o.route_reference||'world',route:o.route?.length?o.route:undefined}));
 };
 function project(x,y,z){let p=scene.projection.map(r=>r[0]*x+r[1]*y+r[2]*z+r[3]);return p[2]>.05?[p[0]/p[2],p[1]/p[2]]:null;}
 function ground(x,y){return scene.ground[0]*x+scene.ground[1]*y+scene.ground[2];}
 function uv(o,forward=0){let a=o.yaw*Math.PI/180,x=o.x+Math.cos(a)*forward,y=o.y+Math.sin(a)*forward;return project(x,y,ground(x,y));}
 function unproject(u,v){let p=scene.inverse.map(r=>r[0]*u+r[1]*v+r[2]);if(Math.abs(p[2])<1e-8)return null;let x=p[0]/p[2],y=p[1]/p[2];return Number.isFinite(x)&&x>=2&&x<=200&&Math.abs(y)<=25?[x,y]:null;}
 function paint(){if(clipPreview){if(bev)bev.render();return;}if(bev&&!bevUpdating)bev.sync(items,selected);if(!img||!scene)return;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0);
  items.forEach((o,i)=>{let center=uv(o),end=uv(o,3);if(!center)return;let color=i===selected?'#ffaa22':'#37cfff';if(bev&&bev.frontRenderer){if(i===selected){ctx.fillStyle=color;ctx.font='14px sans-serif';ctx.fillText(String(i+1),center[0]+10,center[1]+18);}return;}ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=2;let a=o.yaw*Math.PI/180,c=Math.cos(a),s=Math.sin(a),L=o.lwh[0],W=o.lwh[1],H=o.lwh[2],pts=[];
   [0,H].forEach(h=>[[-1,-1],[1,-1],[1,1],[-1,1]].forEach(([dx,dy])=>{let x=o.x+dx*L/2*c-dy*W/2*s,y=o.y+dx*L/2*s+dy*W/2*c;pts.push(project(x,y,ground(x,y)+h));}));
   [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(([a,b])=>{if(pts[a]&&pts[b]){ctx.beginPath();ctx.moveTo(...pts[a]);ctx.lineTo(...pts[b]);ctx.stroke();}});
   ctx.beginPath();ctx.arc(...center,8,0,Math.PI*2);ctx.fill();ctx.font='15px sans-serif';ctx.fillText((i+1)+' '+o.cls,center[0]+12,center[1]);
   if(end){ctx.beginPath();ctx.moveTo(...center);ctx.lineTo(...end);ctx.stroke();ctx.beginPath();ctx.arc(...end,6,0,Math.PI*2);ctx.fill();}
  });
 }
 function renderRows(){rows.textContent='';items.forEach((o,i)=>{let row=document.createElement('div');row.style.cssText='display:flex;gap:8px;align-items:end;flex-wrap:wrap;padding:10px;border:1px solid #334155;margin:6px 0';let title=document.createElement('strong');title.textContent=(i+1)+'. '+o.cls+' · '+o.uid+' · '+o.lwh.map(v=>Number(v).toFixed(2)).join(' × ')+' m'+(o.route_reference==='road'?' · 沿道路直行':o.route?.length>1?' · 自定义路线 '+o.route.length+' 点':' · 固定世界方向')+((o.lwh[1]>5||o.lwh[2]>6)?' ⚠ 尺寸异常，请先在素材工坊校正':'');title.style.cssText='width:100%;font-size:13px';row.appendChild(title);
  [['x','前方 m',2,200],['y','左侧 m',-25,25],['yaw','朝向 °',-360,360],['speed',o.speed_mode==='relative'?'相对速度 m/s':'世界速度 m/s',o.speed_mode==='relative'?-15:0,55]].forEach(([k,label,min,max])=>{let l=document.createElement('label');l.style.cssText='font-size:12px;width:110px';l.textContent=label;let input=document.createElement('input');input.type='number';input.step=k==='yaw'?'5':'.1';input.min=min;input.max=max;input.value=o[k];if(k==='speed'&&o.motion_group==='static'){input.disabled=true;input.title='静态障碍物世界速度固定为 0';}if(k==='yaw'&&o.route?.length>1){input.disabled=true;input.title='沿编辑路线自动转向';}input.onchange=()=>{let v=Number(input.value);if(!Number.isFinite(v)||v<min||v>max){input.value=o[k];return;}transformPlacement(o,{[k]:v});selected=i;save();paint();};l.appendChild(input);row.appendChild(l);});
  let mode=document.createElement('select');mode.style.width='150px';mode.innerHTML='<option value="relative">跟随自车速度</option><option value="absolute">指定世界速度</option>';mode.value=o.speed_mode||'absolute';if(o.motion_group==='static'){mode.innerHTML='<option>静态 · 固定在路面</option>';mode.disabled=true;}mode.onchange=()=>{o.speed_mode=mode.value;o.speed=0;save();renderRows();paint();};row.appendChild(mode);
  let remove=document.createElement('button');remove.type='button';remove.textContent='移除';remove.onclick=()=>{items.splice(i,1);selected=-1;save();renderRows();paint();};row.appendChild(remove);row.onclick=()=>{selected=i;paint();};rows.appendChild(row);
 });}
 host.querySelector('#placementAdd').onclick=async()=>{try{if(items.length>=6)throw Error('最多添加6个目标');let uid=document.getElementById('objClipAsset').value;if(!uid)throw Error('请选择素材');let d=await fetch('/api/taskclip/assets',{cache:'no-store'}).then(r=>r.json());let a=(d.assets||[]).find(a=>a.uid===uid);if(!a||!Array.isArray(a.lwh)||a.lwh.length!==3)throw Error('该素材缺少真实尺寸，请先在素材工坊规范化入库');items.push({uid:a.uid,cls:a.class,lwh:a.lwh,x:18+items.length*7,y:0,yaw:0,speed:0,speed_mode:'relative',route_reference:'road'});applyMotionGroup(items[items.length-1],a);selected=items.length-1;save();renderRows();paint();}catch(e){msg.textContent=e.message;}};
 host.querySelector('#placementScene').onclick=async function(){this.disabled=true;exitPreview();msg.textContent='读取首帧图像与地面标定…';try{let path=document.getElementById('objClipPath').value;let d=await fetch('/api/taskclip/scene',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:path})}).then(r=>r.json());if(!d.ok)throw Error(d.error);let pic=new Image();await new Promise((ok,fail)=>{pic.onload=ok;pic.onerror=fail;pic.src=d.image;});if(path!==document.getElementById('objClipPath').value)throw Error('路径已变化，请重新加载');scene=d;img=pic;resetView();frameCache.clear();frameData.clear();frameData.set(0,Promise.resolve(d));frameCache.set(0,Promise.resolve({data:d,image:pic}));canvas.width=d.width;canvas.height=d.height;canvas.style.display='block';if(bev)bev.setFront(d,canvas);paint();msg.textContent=(d.input_kind==='batch'?'已加载目录内参考clip '+d.reference_clip.split('/').pop()+'。':'已加载首帧。')+'默认沿道路直行并跟随自车速度；相对速度0表示同速。世界速度0表示停在地面。0°朝前，90°朝左。';}catch(e){msg.textContent=e.message||'场景加载失败';}finally{this.disabled=false;}};
 const seek=host.querySelector('#placementSeek'),clock=host.querySelector('#placementClock'),play=host.querySelector('#placementPlay');
 function stopPlayback(){playSeq++;play.textContent='播放';}
 function exitPreview(){clearEffect();if(!clipPreview)return;stopPlayback();frameSeq++;clipPreview=null;host.querySelector('[data-obj-clip-info]')?.remove();if(bev){bev.clearTimeline();bev.sync(items,selected);if(scene)bev.setFront(scene,canvas);}seek.disabled=true;play.disabled=true;clock.textContent='';host.querySelector('#placementEgoSpeed').textContent='自车速度 —';host.querySelector('#placementEvents').textContent='';paint();}
 host.querySelector('#placementEdit').onclick=exitPreview;
 function fetchFrameData(index){if(frameData.has(index))return frameData.get(index);const promise=fetch('/api/taskclip/scene',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:scene.reference_clip||scene.path,index:index})}).then(r=>r.json()).then(d=>{if(!d.ok)throw Error(d.error);return d;});frameData.set(index,promise);promise.catch(()=>frameData.delete(index));while(frameData.size>120)frameData.delete(frameData.keys().next().value);return promise;}
 function fetchFrame(index){if(frameCache.has(index))return frameCache.get(index);const promise=fetchFrameData(index).then(async d=>{let image=new Image();image.src=d.image;await image.decode();return {data:d,image:image};});frameCache.set(index,promise);promise.catch(()=>frameCache.delete(index));while(frameCache.size>8){let first=frameCache.keys().next().value;if(first===currentFrame){let keep=frameCache.get(first);frameCache.delete(first);frameCache.set(first,keep);}else frameCache.delete(first);}return promise;}
 async function bufferPreview(preview){let cursor=1,done=1;const count=Math.min(60,preview.stems.length);await Promise.all(Array.from({length:3},async()=>{while(cursor<count&&clipPreview===preview){const i=cursor++;await fetchFrameData(i);done++;if(clipPreview===preview)play.textContent='缓冲 '+done+'/'+count;}}));if(clipPreview===preview){play.textContent='播放';play.disabled=false;}}
 async function showTimelineFrame(index){if(!clipPreview)return;const preview=clipPreview,seq=++frameSeq;clock.textContent='加载第 '+(index+1)+' 帧…';const f=await fetchFrame(index);if(seq!==frameSeq||clipPreview!==preview)return;currentFrame=index;canvas.width=f.data.width;canvas.height=f.data.height;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(f.image,0,0);for(const event of preview.events.filter(e=>e.frame===index)){ctx.fillStyle=event.blocking?'#ff4545':'#ffbb40';for(const q of event.detail?.points_lidar||[]){const uv=f.data.projection.map(row=>row[0]*q[0]+row[1]*q[1]+row[2]*q[2]+row[3]);if(uv[2]>.1){ctx.beginPath();ctx.arc(uv[0]/uv[2],uv[1]/uv[2],2.5,0,Math.PI*2);ctx.fill();}}}bev.setFront(Object.assign({},f.data,{world_to_frame:preview.world_to_frame[index]}),canvas);bev.setTimelineFrame(index,host.querySelector('#placementFollow').checked);if(window.__renderObjClipInfo){const objects=[];for(const t of preview.real||[])if(t.points[index])objects.push({source:'real',class:t.class,track_id:t.id,speed_mps:t.speed_mps?.[index],in_front:true});for(const t of preview.synthetic||[])if(t.points[index])objects.push({source:'synthetic',class:t.class,track_id:'synthetic_'+t.id,speed_mps:t.speed_mps?.[index],in_front:true});window.__renderObjClipInfo({container:viewport,module:'obj',frame:{stem:preview.stems[index],objects,telemetry:{clip:preview.clip,camera:preview.camera,frame_index:index+1,frame_count:preview.stems.length,time_s:preview.times[index],ego_speed_mps:preview.ego_speed_mps?.[index],speed_source:'lidar_odometry',tips:preview.events.filter(e=>e.frame===index).slice(0,1).map(eventText)}},index,total:preview.stems.length,context:'planning'});}seek.value=index;const speed=preview.ego_speed_mps?.[index],speedLabel=host.querySelector('#placementEgoSpeed');speedLabel.textContent=Number.isFinite(speed)?'自车 '+(speed*3.6).toFixed(1)+' km/h':'自车速度 —';speedLabel.title=Number.isFinite(speed)?speed.toFixed(2)+' m/s · 雷达里程计估计':'当前片段无速度数据';const events=preview.events.filter(e=>e.frame===index);clock.textContent=(index+1)+'/'+preview.stems.length+' · '+preview.times[index].toFixed(2)+'s'+(events.length?' · '+events.map(e=>eventText(e)).join('；'):' · 本帧无拦截');if(index+1<preview.stems.length)fetchFrame(index+1).catch(()=>{});}
 function eventText(e){const d=e.detail;const detail=d?" · 车体内 "+d.n_points_in_box+" 点 / 缓冲区 "+d.buffer_points+" 点"+(d.centroid_lidar?" · 障碍在自车前方 "+d.centroid_lidar[0].toFixed(1)+"m，"+(d.centroid_lidar[1]>=0?"左侧 ":"右侧 ")+Math.abs(d.centroid_lidar[1]).toFixed(1)+"m":"")+" · 未标注雷达障碍":"";return ({real_cloud_collision:'车体内点云碰撞',clearance_warning:'缓冲区接近（不拦截）',synthetic_collision:'目标间碰撞',out_of_range:'超出可渲染范围',insufficient_visible_frames:'可评估帧数不足'}[e.type]||e.type)+'：目标 '+e.targets.map(i=>i+1).join('、')+detail;}
 host.querySelector('#placementTimeline').onclick=async function(){clearEffect();this.disabled=true;msg.textContent='计算整段世界轨迹、真实车轨迹和碰撞…';try{const p=window.__objPlacements(),rev=revision,previewPath=scene.path;const d=await fetch('/api/taskclip/timeline',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:scene.reference_clip||scene.path,placements:p})}).then(r=>r.json());if(revision!==rev||previewPath!==document.getElementById('objClipPath').value)throw Error('摆放或路径已变化，请重新预览');if(!d.ok)throw Error(d.error);if(!bev)throw Error('3D编辑器未加载');stopPlayback();if(d.resolved_placements){d.resolved_placements.forEach((p,i)=>{if(items[i]?.route_reference==='road')Object.assign(items[i],{route:p.route,yaw:p.yaw});});localStorage.setItem(key,JSON.stringify(items));renderRows();}clipPreview=d;bev.setTimeline(d);bev.fitTimeline();seek.max=d.stems.length-1;seek.disabled=false;play.disabled=true;const box=host.querySelector('#placementEvents');box.textContent='';const blockers=d.events.filter(e=>e.blocking||e.type==='clearance_warning');blockers.slice(0,100).forEach(e=>{let b=document.createElement('button');b.type='button';b.style.cssText='color:'+(e.blocking?'#ff8c8c':'#ffcd74')+';background:transparent;font-size:13px;padding:6px';b.textContent='第'+(e.frame+1)+'帧 '+eventText(e);b.onclick=()=>{stopPlayback();showTimelineFrame(e.frame).catch(err=>msg.textContent=err.message);};box.appendChild(b);});msg.textContent=(d.blocked?'存在碰撞拦截，调整后再提交。':'整段检查通过。')+' 真实轨迹来自原始3D标注。'+(d.warnings||[]).join(' ');await showTimelineFrame(0);bufferPreview(d).catch(e=>{if(clipPreview===d){play.textContent="播放";msg.textContent="预览缓冲失败："+e.message;}});}catch(e){msg.textContent=e.message;}finally{this.disabled=false;}};
 host.querySelector('#placementRecommend').onclick=async function(){this.disabled=true;this.textContent='修正中…';recommendPanel.textContent='正在基于当前各对象路线检查整段碰撞并搜索小幅修正…';try{const rev=revision,path=document.getElementById('objClipPath').value,placements=window.__objPlacements();const response=await fetch('/api/taskclip/recommend',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:scene.reference_clip||scene.path,placements})});const d=await response.json();if(revision!==rev||path!==document.getElementById('objClipPath').value)throw Error('参数已变化，请重新推荐');if(!d.ok)throw Error(d.error);recommendPanel.replaceChildren();if(!d.suggestions?.length){recommendPanel.textContent=d.message||'当前路线不需要修正';return;}for(const suggestion of d.suggestions){const line=document.createElement('div');line.style.cssText='padding:6px 0';const label=document.createElement('span');label.textContent=suggestion.title+'：'+suggestion.message+' ';const apply=document.createElement('button');apply.type='button';apply.textContent='应用并预览';apply.onclick=()=>{exitPreview();items=items.map((o,i)=>Object.assign({},o,suggestion.placements[i]));save();renderRows();paint();recommendPanel.textContent='已应用路线修正，正在重新预览整段。';host.querySelector('#placementTimeline').click();};line.append(label,apply);recommendPanel.appendChild(line);}}catch(e){recommendPanel.textContent='推荐未完成：'+e.message;}finally{this.disabled=false;this.textContent='推荐路线';}};

 seek.oninput=()=>{stopPlayback();showTimelineFrame(Number(seek.value)).catch(e=>msg.textContent=e.message);};
 play.onclick=()=>{if(!clipPreview)return;if(play.textContent==='暂停'){stopPlayback();return;}const token=++playSeq;play.textContent='暂停';if(currentFrame>=clipPreview.stems.length-1)currentFrame=-1;const step=async()=>{if(token!==playSeq||!clipPreview)return;const next=currentFrame+1;if(next>=clipPreview.stems.length){stopPlayback();return;}const start=performance.now();try{await showTimelineFrame(next);}catch(e){msg.textContent=e.message;stopPlayback();return;}if(token!==playSeq||!clipPreview)return;const delay=next+1<clipPreview.times.length?(clipPreview.times[next+1]-clipPreview.times[next])*1000:100;setTimeout(step,Math.max(0,delay-(performance.now()-start)));};step();};
 const point=e=>{let r=canvas.getBoundingClientRect();return [(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height];};
 canvas.onpointerdown=e=>{if(!scene||clipPreview)return;let p=point(e),best=26;drag=null;items.forEach((o,i)=>{[['move',uv(o)],['yaw',uv(o,3)]].forEach(([kind,v])=>{if(!v)return;let dist=Math.hypot(v[0]-p[0],v[1]-p[1]);if(dist<best){best=dist;drag={kind,i};}});});if(drag){selected=drag.i;canvas.setPointerCapture(e.pointerId);paint();}};
 canvas.onpointermove=e=>{if(!drag)return;let p=unproject(...point(e));if(!p)return;let o=items[drag.i];if(drag.kind==='move'){transformPlacement(o,{x:+p[0].toFixed(2),y:+p[1].toFixed(2)});}else{transformPlacement(o,{yaw:+(Math.atan2(p[1]-o.y,p[0]-o.x)*180/Math.PI).toFixed(1)});}paint();};
 canvas.onpointerup=canvas.onpointercancel=()=>{if(drag){drag=null;save();renderRows();}};renderRows();
 function mountBev(){if(bev||!window.ObjBevEditor)return;try{bev=new window.ObjBevEditor(host.querySelector('#placementBev3d'),function(i,p){Object.assign(items[i],p);if(bev.routeEditing||bev.toolMode==='rotate')items[i].route_reference='world';bevUpdating=true;save();renderRows();paint();bevUpdating=false;},function(i){selected=i;bevUpdating=true;renderRows();paint();bevUpdating=false;});const controls=host.querySelector('[data-workspace-controls]');controls.append(...bev.toolbar.childNodes);bev.toolbar.remove();bev.toolbar=controls;host.querySelector('#placementWorkspace').__layoutFullscreen();bev.onRoadAlign=async index=>{const button=bev.toolbar.querySelector('[data-road-align]');button.disabled=true;recommendPanel.textContent='正在根据当前clip自车行驶方向生成直行路线…';try{const rev=revision,path=document.getElementById('objClipPath').value,p=window.__objPlacements()[index];const d=await fetch('/api/taskclip/road-route',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:scene.reference_clip||scene.path,placements:[p]})}).then(r=>r.json());if(rev!==revision||path!==document.getElementById('objClipPath').value)throw Error('参数已变化，请重试');if(!d.ok)throw Error(d.error);Object.assign(items[index],d.placements[0]);selected=index;save();renderRows();paint();recommendPanel.textContent=d.message;}catch(e){recommendPanel.textContent=e.message;}finally{button.disabled=false;}};bev.sync(items,selected);if(scene)bev.setFront(scene,canvas);}catch(e){msg.textContent='3D 编辑器启动失败：'+e.message;}}
 if(items.length){
  fetch('/api/taskclip/assets',{cache:'no-store'}).then(r=>r.json()).then(d=>{
   const byId=new Map((d.assets||[]).map(a=>[a.uid,a]));
   for(const item of items){const asset=byId.get(item.uid);if(asset)applyMotionGroup(item,asset);}
   localStorage.setItem(key,JSON.stringify(items));renderRows();paint();
  }).catch(()=>{});
 }
 window.addEventListener('obj-bev-ready',mountBev);mountBev();
}
setInterval(init,700);init();
})();
