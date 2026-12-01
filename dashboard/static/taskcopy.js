/* Task record search/copy: explicit table integration, no DOM scanning or timers. */
(function(){
'use strict';
var queries={TSR:'',OBJ:'',GND:''},timer,composing=false;
try{Object.assign(queries,JSON.parse(localStorage.getItem('psim.tasks.search.v1')||'{}'));}catch(e){}
function moduleKey(m){return String(m||window.__taskCenterModule||'TSR').toUpperCase();}
function esc(v){return String(v==null?'':v).replace(/[&<>"']/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];});}
function normal(v){return String(v||'').toLowerCase().replace(/\\/g,'/');}
function query(m){return String(queries[moduleKey(m)]||'');}
function matches(key,record,detail,value){
 var q=normal(value).trim();if(!q)return true;
 record=record||{};detail=detail||{};
 return [key,record.id,record.name,record.task_name,record.path,record.source,record.source_root,record.root,
         record.manualData&&record.manualData.source,detail.task_name,detail.name,detail.source_root,detail.source,detail.root]
  .some(function(v){return normal(v).indexOf(q)>=0;});
}
function markup(m){var key=moduleKey(m),q=query(key);return '<label style="display:flex;align-items:center;gap:6px;margin-left:auto;min-width:0;font-size:13px;color:#a6b6c9">'+
 '<input data-task-search data-search-module="'+esc(key)+'" aria-label="搜索任务名称或数据路径" placeholder="搜索任务名称 / 数据路径" value="'+esc(q)+'" '+
 'style="width:clamp(180px,28vw,400px);max-width:100%;min-width:0;box-sizing:border-box;height:32px;padding:5px 9px;background:#090e1a;color:#e2e8f0;border:1px solid #334155;border-radius:6px;font-size:13px">'+
 '<button type="button" data-task-search-reset style="height:30px;padding:3px 9px;background:#17212d;color:#a9c7e6;border:1px solid #334155;border-radius:5px;font-size:12px">重置</button></label>';}
function selection(){var input=document.activeElement;return input&&input.hasAttribute('data-task-search')?{start:input.selectionStart,end:input.selectionEnd}:null;}
function restore(box,s){if(!s)return;var input=box.querySelector('[data-task-search]');if(input){input.focus({preventScroll:true});if(input.setSelectionRange)input.setSelectionRange(s.start,s.end);}}
function update(input,immediate){var m=input.getAttribute('data-search-module');queries[moduleKey(m)]=input.value;try{localStorage.setItem('psim.tasks.search.v1',JSON.stringify(queries));}catch(e){}clearTimeout(timer);var apply=function(){if(window.__jtPage)window.__jtPage.p=0;if(window.__jtRender)window.__jtRender();};if(immediate)apply();else timer=setTimeout(apply,180);}
function notify(text,ok){var node=document.getElementById('__tcToast');if(!node){node=document.createElement('div');node.id='__tcToast';node.setAttribute('role','status');node.style.cssText='position:fixed;left:50%;bottom:40px;transform:translateX(-50%);padding:9px 16px;border-radius:6px;font-size:13px;z-index:99999;pointer-events:none;color:#eef6ff';document.body.append(node);}node.textContent=text;node.style.background=ok?'#16401f':'#5c1f1f';node.hidden=false;clearTimeout(node.__timer);node.__timer=setTimeout(function(){node.hidden=true;},1700);}
function copy(text){
 if(navigator.clipboard&&window.isSecureContext)return navigator.clipboard.writeText(text);
 return new Promise(function(resolve,reject){var ta=document.createElement('textarea');ta.value=text;ta.style.cssText='position:fixed;left:-9999px;top:0';document.body.append(ta);ta.select();try{if(document.execCommand('copy'))resolve();else reject(Error('Copy rejected'));}catch(e){reject(e);}finally{ta.remove();}});
}
window.__taskRecordTools={esc:esc,query:query,matches:matches,markup:markup,selection:selection,restore:restore,canRender:function(){return !composing;}};
document.addEventListener('input',function(e){if(e.target.matches('#jrBox [data-task-search]')&&!e.isComposing)update(e.target,false);});
document.addEventListener('compositionstart',function(e){if(e.target.matches('#jrBox [data-task-search]')){composing=true;clearTimeout(timer);}});
document.addEventListener('compositionend',function(e){if(e.target.matches('#jrBox [data-task-search]')){composing=false;update(e.target,false);}});
document.addEventListener('keydown',function(e){if(e.target.matches('#jrBox [data-task-search]')&&e.key==='Escape'){e.target.value='';update(e.target,true);}});
document.addEventListener('click',function(e){var button=e.target.closest('#jrBox [data-task-search-reset]');if(button){var input=button.closest('#jrBox').querySelector('[data-task-search]');input.value='';update(input,true);}});
document.addEventListener('dblclick',function(e){var cell=e.target.closest('#jrBox [data-task-copy]');if(!cell)return;var text=cell.getAttribute('data-task-copy');if(!text||text==='-')return;e.preventDefault();copy(text).then(function(){notify(cell.classList.contains('jt-path')?'已复制完整数据路径':'已复制完整任务名称',true);},function(){notify('复制失败，请手动选择复制',false);});});
// If another loader rendered the table before this deferred script was ready, render once.
if(document.getElementById('jrBox')&&window.__jtRender)window.__jtRender();
})();
