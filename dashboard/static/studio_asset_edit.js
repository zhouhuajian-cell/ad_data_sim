/* Edit a published asset explicitly; never silently create another UID. */
(()=>{
 function init(){
  const params=document.getElementById('studioParams');if(!params)return;
  const box=document.createElement('div');
  box.style.cssText='display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:16px;border:1px solid #334155;border-radius:8px;margin-bottom:16px';
  const label=document.createElement('label');label.textContent='校正已有 OBJ 素材';
  const input=document.createElement('input');input.placeholder='搜索或选择素材 UID';input.setAttribute('list','studioExistingAssets');input.style.cssText='min-width:280px;padding:9px;background:#0b1017;border:1px solid #334155;border-radius:6px';
  const list=document.createElement('datalist');list.id='studioExistingAssets';
  const btn=document.createElement('button');btn.textContent='载入校正';btn.type='button';
  const status=document.createElement('span');status.style.fontSize='13px';
  box.append(label,input,list,btn,status);params.before(box);
  function refresh(){fetch('/api/taskclip/assets').then(r=>r.json()).then(d=>{list.replaceChildren(...d.assets.map(a=>{const o=document.createElement('option');o.value=a.uid;o.label=a.class+' · '+(a.lwh||[]).map(x=>Number(x).toFixed(2)).join(' × ')+' m';return o;}));});}
  btn.onclick=async()=>{btn.disabled=true;status.textContent='正在载入原始模型…';try{const r=await fetch('/api/studio/v2/edit-asset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({uid:input.value.trim()})});const d=await r.json();if(!d.ok)throw Error(d.error||'载入失败');window.dispatchEvent(new CustomEvent('studio-edit-asset',{detail:d}));status.textContent='校正对象：'+d.uid;}catch(e){status.textContent=e.message;}finally{btn.disabled=false;}};
  window.addEventListener('obj-asset-updated',refresh);refresh();
 }
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();
