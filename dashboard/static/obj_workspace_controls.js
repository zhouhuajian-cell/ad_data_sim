(function(){
'use strict';
window.installObjWorkspaceControls=function(workspace){
 if(workspace.dataset.controlsReady)return;
 workspace.dataset.controlsReady='1';
 const seek=workspace.querySelector('#placementSeek'),playback=seek.previousElementSibling,legend=seek.nextElementSibling;
 const controls=workspace.querySelector('#placementSceneActions');
 controls.dataset.workspaceControls='';
 controls.append(...playback.childNodes);playback.remove();
 const progress=document.createElement('div');progress.dataset.workspaceProgress='';
 seek.before(progress);progress.append(seek);
 const toggle=document.createElement('button');toggle.type='button';toggle.dataset.controlsToggle='';toggle.textContent='展开控制';toggle.setAttribute('aria-expanded','false');toggle.setAttribute('aria-controls',controls.id);toggle.title='展开功能区；Esc 退出全屏';progress.append(toggle);
 legend.dataset.workspaceLegend='';
 const style=document.createElement('style');style.textContent=`
 [data-workspace-controls]{display:flex!important;align-items:center;flex-wrap:nowrap!important;gap:6px!important;overflow-x:auto;white-space:nowrap;margin:4px 0 8px!important;padding-bottom:4px}
 [data-workspace-controls]>*{flex:0 0 auto!important}
 [data-workspace-controls] button,[data-workspace-controls] select{font-size:13px!important;min-height:34px!important;height:34px!important;padding:0 12px!important;border-radius:7px!important;white-space:nowrap}
 [data-workspace-controls] label{font-size:13px!important}
 [data-workspace-progress]{display:flex;align-items:center;gap:8px}
 [data-workspace-progress] input{flex:1;min-width:0}
 [data-controls-toggle]{display:none;font-size:12px!important;min-height:28px!important;padding:3px 10px!important;white-space:nowrap;flex:0 0 auto;background:#253448!important;color:#dce8f7!important;border:1px solid #45566b!important;border-radius:6px}
 [data-placement-workspace]:fullscreen [data-workspace-progress]{position:sticky;top:0;z-index:12;background:#17212d;padding:3px 0}
 [data-placement-workspace]:fullscreen [data-controls-toggle]{display:block}
 [data-placement-workspace]:fullscreen:not([data-controls-expanded="true"]) [data-workspace-controls],
 [data-placement-workspace]:fullscreen:not([data-controls-expanded="true"]) #placementRecommendResults,
 [data-placement-workspace]:fullscreen:not([data-controls-expanded="true"]) [data-workspace-legend],
 [data-placement-workspace]:fullscreen:not([data-controls-expanded="true"]) [data-info],
 [data-placement-workspace]:fullscreen:not([data-controls-expanded="true"]) [data-distance],
 [data-placement-workspace]:fullscreen:not([data-controls-expanded="true"]) #placementEvents{display:none!important}
 `;workspace.append(style);
 const layout=()=>{const stage=workspace.querySelector('[data-stage]'),grid=workspace.querySelector('[data-placement-grid]');if(!stage||!grid)return;
  stage.style.height=document.fullscreenElement===workspace?Math.max(240,window.innerHeight-grid.getBoundingClientRect().top-55)+'px':'540px';
 };
 workspace.__layoutFullscreen=layout;
 const setExpanded=value=>{workspace.dataset.controlsExpanded=String(value);toggle.setAttribute('aria-expanded',String(value));toggle.textContent=value?'收起控制':'展开控制';requestAnimationFrame(layout);};
 toggle.onclick=()=>setExpanded(workspace.dataset.controlsExpanded!=='true');
 document.addEventListener('fullscreenchange',()=>setExpanded(false));
 window.addEventListener('resize',layout);
};
})();
