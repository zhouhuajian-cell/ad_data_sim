/* Online acquisition is separate from review/publish. No API credential in browser. */
(function () {
  'use strict';
  const host = document.getElementById('blendkitPanel');
  if (!host) return;
  let page = 1, next = false, loading = false, lastTasks = "";
  const $ = id => document.getElementById(id);
  const api = async (url, opts) => {
    const response = await fetch('/api/blendkit/' + url, opts);
    const data = await response.json();
    if (!response.ok || !data.ok) throw Error(data.error || '请求失败');
    return data;
  };
  const node = (tag, text, cls) => {
    const el = document.createElement(tag); if (text) el.textContent = text;
    if (cls) el.className = cls; return el;
  };
  const button = (text, fn) => {
    const b = node('button', text); b.type = 'button'; b.onclick = fn; return b;
  };
  async function search(reset) {
    if (loading) return;
    if (reset) page = 1;
    loading = true; $('bkSearch').disabled = true; $('bkMessage').textContent = '正在搜索…';
    try {
      const params = new URLSearchParams({q: $('bkQuery').value, type: $('bkType').value, page,
        free: $('bkFree').checked ? '1' : '0'});
      const d = await api('search?' + params);
      $('bkResults').replaceChildren(); next = d.has_next;
      for (const a of d.items) {
        const card = node('article', '', 'bk-card');
        const img = node('img'); img.src = a.thumbnail; img.alt = a.name; img.loading = 'lazy';
        img.onclick = () => {
          $('bkLargeImage').src = a.thumbnail; $('bkLargeTitle').textContent = a.name;
          $('bkLargeInfo').textContent = `${a.author} · ${a.license || '授权未提供'} · ${a.polygons || '—'} 面\n模型包围盒（源单位）: ${(a.dimensions || []).map(x => Number.isFinite(x) ? x.toFixed(2) : '—').join(' × ')}\n尺寸需要在导入后确认。`;
          $('bkPreviewDialog').showModal();
        };
        card.append(img, node('strong', a.name), node('small', `${a.author} · ${a.free ? '免费' : '订阅素材'} · ${a.license || ''}`));
        const actions = node('div', '', 'bk-actions');
        actions.append(button('下载到工坊', async () => {
          try {
            const d = await api('import', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({asset_id: a.id})});
            $('bkMessage').textContent = d.reused ? '已找到现有下载记录' : '已加入后台下载队列'; refresh();
          } catch (e) { $('bkMessage').textContent = e.message; }
        }));
        const link = node('a', '来源'); link.href = a.url; link.target = '_blank'; link.rel = 'noopener'; actions.append(link); card.append(actions);
        $('bkResults').append(card);
      }
      $('bkMessage').textContent = `${d.total} 个结果 · 第 ${page} 页`;
    } catch (e) { $('bkMessage').textContent = e.message; }
    finally { loading = false; $('bkSearch').disabled = false; $('bkPrev').disabled = page <= 1; $('bkNext').disabled = !next; }
  }
  $('bkSearch').onclick = () => search(true);
  $('bkQuery').onkeydown = e => { if (e.key === 'Enter') search(true); };
  $('bkPrev').onclick = () => { if (page > 1) { page--; search(false); } };
  $('bkNext').onclick = () => { if (next) { page++; search(false); } };
  $('bkClosePreview').onclick = () => $('bkPreviewDialog').close();
  async function refresh() {
    try {
      const d = await api('tasks'); $('bkConnection').textContent = d.configured ? '账户凭据已配置' : '未配置账户凭据（可浏览免费素材）';
      const signature = JSON.stringify(d.items); if(signature === lastTasks) return; lastTasks = signature;
      $('bkTasks').replaceChildren();
      for (const t of d.items) {
        const row = node('div', '', 'bk-task');
        const states = {queued: '排队', running: '下载中', completed: '已完成', failed: '失败'};
        row.append(node('span', t.name || t.asset_id), node('small', `${states[t.state] || t.state} ${t.progress || 0}% · ${t.error || t.message || ''}`));
        if (t.state === 'completed' && t.studio_task) row.append(button('检查并入库', () => {
          $('studioTabObj').click();
          window.dispatchEvent(new CustomEvent('studio-blendkit-import', {detail: t}));
          $('studioParams').scrollIntoView({behavior: 'smooth', block: 'start'});
        }));
        if (t.state === 'completed') {
          const link = node('a', '原生文件'); link.href = '/api/blendkit/source?task=' + t.task; link.download = ''; row.append(link);
        }
        if (t.state === 'failed') row.append(button('重试', async () => {
          try { await api('import', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({asset_id: t.asset_id})}); refresh(); }
          catch (e) { $('bkMessage').textContent = e.message; }
        }));
        $('bkTasks').append(row);
      }
    } catch (e) { $('bkConnection').textContent = e.message; }
  }
  host.addEventListener('toggle', () => { if (host.open) refresh(); });
  setInterval(() => { if (host.open && !document.hidden && !document.getElementById('view-studio').classList.contains('hidden')) refresh(); }, 5000);
  refresh();
})();
