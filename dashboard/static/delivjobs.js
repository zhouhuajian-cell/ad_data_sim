/* Delivery: pick specific tasks to export (not export everything) */
(function () {
  'use strict';

  var state = { module: 'obj', tasks: [], picked: {}, query: '' };

  function $(id) { return document.getElementById(id); }

  function ensureBox() {
    var panel = $('delivPath');
    if (!panel) return null;
    var host = $('__dlgJobs');
    if (host) return host;
    var wrap = panel.closest('div').parentElement;   // 交付路径区块
    host = document.createElement('div');
    host.id = '__dlgJobs';
    host.style.cssText = 'margin:10px 0 12px;border:1px solid #21262d;border-radius:8px;overflow:hidden';
    host.innerHTML =
      '<div style="display:flex;align-items:center;gap:8px;padding:8px 12px;background:#161b24;' +
      'border-bottom:1px solid #21262d">' +
      '<span style="color:#e2e8f0;font-size:11.5px;font-weight:600">选择任务</span>' +
      '<span id="__dlgTabs" style="display:flex;gap:6px"></span>' +
      '<input id="__dlgJobQ" placeholder="搜索任务号…" style="flex:1;min-width:120px;' +
      'background:#0d1117;border:1px solid #30363d;border-radius:5px;color:#c9d1d9;' +
      'font-size:11px;padding:4px 8px;outline:none">' +
      '<span id="__dlgSelAll" style="cursor:pointer;color:#58a6ff;font-size:11px">全选</span>' +
      '<span id="__dlgSelNone" style="cursor:pointer;color:#8b949e;font-size:11px">清空</span>' +
      '<span id="__dlgSelCnt" style="color:#8b949e;font-size:11px"></span>' +
      '</div>' +
      '<div id="__dlgJobList" style="max-height:150px;overflow:auto;padding:4px 6px"></div>';
    wrap.appendChild(host);

    host.querySelector('#__dlgJobQ').addEventListener('input', function () {
      state.query = this.value.trim();
      renderList();
    });
    host.querySelector('#__dlgSelAll').onclick = function () {
      visibleJobs().forEach(function (j) { state.picked[j] = true; });
      renderList();
    };
    host.querySelector('#__dlgSelNone').onclick = function () {
      state.picked = {};
      renderList();
    };
    ['obj', 'tsr', 'gnd'].forEach(function (m) {
      var b = document.createElement('span');
      b.textContent = m.toUpperCase();
      b.dataset.m = m;
      b.style.cssText = 'cursor:pointer;font-size:11px;padding:2px 8px;border-radius:4px;' +
        'border:1px solid #30363d;color:#8b949e';
      b.onclick = function () {
        state.module = m;
        state.picked = {};
        loadTasks();
      };
      host.querySelector('#__dlgTabs').appendChild(b);
    });
    return host;
  }

  function paintTabs() {
    var host = $('__dlgJobs');
    if (!host) return;
    Array.prototype.forEach.call(host.querySelectorAll('#__dlgTabs span'), function (b) {
      var on = b.dataset.m === state.module;
      b.style.background = on ? '#1f6feb' : 'transparent';
      b.style.color = on ? '#fff' : '#8b949e';
      b.style.borderColor = on ? '#1f6feb' : '#30363d';
    });
  }

  function visibleJobs() {
    var q = (state.query || '').toLowerCase();
    return state.tasks.filter(function (t) {
      return !q || (t.job || '').toLowerCase().indexOf(q) >= 0;
    }).map(function (t) { return t.job; });
  }

  function renderList() {
    var host = $('__dlgJobs');
    if (!host) return;
    var list = host.querySelector('#__dlgJobList');
    var tasks = state.tasks.filter(function (t) {
      var q = (state.query || '').toLowerCase();
      return !q || (t.job || '').toLowerCase().indexOf(q) >= 0;
    });
    if (!tasks.length) {
      list.innerHTML = '<div style="padding:8px;color:#8b949e;font-size:11px">' +
        (state.tasks.length ? '无匹配任务' : '该模块暂无任务') + '</div>';
    } else {
      var html = '';
      tasks.slice(0, 120).forEach(function (t) {
        var on = !!state.picked[t.job];
        html += '<label style="display:flex;align-items:center;gap:7px;padding:4px 6px;' +
          'border-radius:4px;cursor:pointer;font-size:11px;color:#c9d1d9">' +
          '<input type="checkbox" data-job="' + t.job + '" ' + (on ? 'checked' : '') +
          ' style="accent-color:#1f6feb">' +
          '<span style="font-family:monospace">' + t.job + '</span>' +
          '<span style="color:#8b949e">' + (t.state || '') + ' · ' + (t.done || 0) +
          '/' + (t.frames || 0) + '</span></label>';
      });
      list.innerHTML = html;
      Array.prototype.forEach.call(list.querySelectorAll('input[data-job]'), function (cb) {
        cb.onchange = function () {
          if (cb.checked) state.picked[cb.dataset.job] = true;
          else delete state.picked[cb.dataset.job];
          updateCount();
        };
      });
    }
    paintTabs();
    updateCount();
  }

  function updateCount() {
    var n = Object.keys(state.picked).length;
    var el = $('__dlgSelCnt');
    if (el) el.textContent = n ? ('已选 ' + n) : '';
    // 模块勾选状态与任务选择联动提示
    var msg = $('delivCheckMsg');
    if (msg && n && !msg.textContent) msg.textContent = '已选 ' + n + ' 个任务，点「开始导出」';
  }

  function loadTasks() {
    var host = ensureBox();
    if (!host) return;
    paintTabs();
    host.querySelector('#__dlgJobList').innerHTML =
      '<div style="padding:8px;color:#8b949e;font-size:11px">加载中…</div>';
    fetch('/api/taskclip/list?module=' + encodeURIComponent(state.module), { cache: 'no-store' })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        state.tasks = (d.tasks || []).filter(function (t) { return t.job; });
        renderList();
      })
      .catch(function (e) {
        host.querySelector('#__dlgJobList').innerHTML =
          '<div style="padding:8px;color:#f85149;font-size:11px">加载失败：' + e + '</div>';
      });
  }

  // 接管导出：带上 jobs
  function hookExport() {
    if (window.__dlgJobExportHooked) return;
    var go = document.getElementById('delivGo');
    if (!go) return;
    window.__dlgJobExportHooked = true;
    go.onclick = function () {
      var mods = [].slice.call(document.querySelectorAll('.delivMod'))
        .filter(function (x) { return x.checked; }).map(function (x) { return x.value; });
      var stat = document.getElementById('delivStat');
      var res = document.getElementById('delivRes');
      var path = (document.getElementById('delivPath').value || '').trim();
      var jobs = Object.keys(state.picked);
      if (!mods.length) { if (stat) stat.textContent = '至少选一个模块'; return; }
      if (!path) { if (stat) stat.textContent = '请填交付路径'; return; }
      if (!jobs.length) { if (stat) stat.textContent = '请先在「选择任务」里勾选任务'; return; }
      go.disabled = true;
      if (stat) { stat.style.color = '#8B95A5'; stat.textContent = '导出中…（' + jobs.length + ' 个任务）'; }
      if (res) res.innerHTML = '';
      fetch('/api/delivery/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modules: mods, path: path, jobs: jobs })
      })
        .then(function (r) { return r.json(); })
        .then(function (d) {
          go.disabled = false;
          if (!d.ok && !(d.results || []).length) {
            if (stat) { stat.style.color = '#F85149'; stat.textContent = '失败：' + (d.error || ''); }
            return;
          }
          if (stat) {
            stat.style.color = d.ok ? '#D29922' : '#F85149';
            stat.textContent = '导出校验：' + d.succeeded + '/' + d.total + ' 个任务成功（训练资格见包内清单） → ' + (d.win || d.path);
          }
          if (res) {
            res.replaceChildren();
            (d.results || []).forEach(function (r) {
              var row = document.createElement('div');
              row.style.cssText = 'font-size:13px;line-height:1.7;color:' + (r.ok ? '#D29922' : '#F85149');
              row.textContent = (r.ok ? '已导出' : '失败') + ' [' + (r.module || '') + '] ' + (r.job || '') +
                (r.count !== undefined ? ' ' + r.count + '/' + r.total + ' 帧' : '') +
                (r.error ? ' · ' + r.error : '') + (r.warning ? ' · ' + r.warning : '') +
                (r.out ? ' · ' + r.out : '') + (r.failure_report ? ' · 原因清单：' + r.failure_report : '');
              row.title = r.out || r.failure_report || '';
              res.appendChild(row);
            });

          }
        })
        .catch(function (e) {
          go.disabled = false;
          if (stat) { stat.style.color = '#F85149'; stat.textContent = '请求失败：' + e; }
        });
    };
  }

  function boot() {
    if (!document.getElementById('delivPath')) return;
    if (!ensureBox()) return;
    hookExport();
    if (!state.tasks.length) loadTasks();
  }

  new MutationObserver(function () {
    if (document.getElementById('delivPath') && !document.getElementById('__dlgJobs')) boot();
  }).observe(document.body, { childList: true, subtree: true });
  setInterval(boot, 3000);
})();
