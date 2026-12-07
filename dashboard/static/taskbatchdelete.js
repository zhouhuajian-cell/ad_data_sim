/* Task center: batch delete via floating panel — never mutates the task table (app re-renders it every 2s) */
(function () {
  'use strict';

  var picked = {};
  var tasks = [];
  var mod = 'obj';
  var query = '';
  var open = false;

  function $(id) { return document.getElementById(id); }

  function panel() {
    var p = $('__bdPanel');
    if (p) return p;
    p = document.createElement('div');
    p.id = '__bdPanel';
    p.style.cssText = 'position:fixed;left:16px;bottom:16px;z-index:9997;display:none;' +
      'width:430px;max-height:60vh;flex-direction:column;background:#161b22;' +
      'border:1px solid #30363d;border-radius:8px;box-shadow:0 10px 30px rgba(0,0,0,.55);' +
      'font-size:12px;color:#c9d1d9;overflow:hidden';
    p.innerHTML =
      '<div style="display:flex;align-items:center;gap:8px;padding:8px 10px;' +
      'border-bottom:1px solid #21262d;background:#0d1117">' +
      '<span style="font-weight:600;color:#e2e8f0">批量删除任务</span>' +
      '<span id="__bdTabs" style="display:flex;gap:5px"></span>' +
      '<span id="__bdClose" style="margin-left:auto;cursor:pointer;color:#8b949e;font-size:15px">×</span>' +
      '</div>' +
      '<div style="display:flex;align-items:center;gap:6px;padding:7px 10px;border-bottom:1px solid #21262d">' +
      '<input id="__bdQ" placeholder="搜索任务号 / 路径…" style="flex:1;min-width:0;background:#0d1117;' +
      'border:1px solid #30363d;border-radius:5px;color:#c9d1d9;font-size:11px;padding:4px 7px;outline:none">' +
      '<span id="__bdAll" style="cursor:pointer;color:#58a6ff;font-size:11px">全选</span>' +
      '<span id="__bdNone" style="cursor:pointer;color:#8b949e;font-size:11px">清空</span>' +
      '</div>' +
      '<div id="__bdList" style="flex:1;overflow:auto;padding:4px 6px"></div>' +
      '<div style="display:flex;align-items:center;gap:8px;padding:8px 10px;border-top:1px solid #21262d">' +
      '<span id="__bdCnt" style="color:#8b949e;font-size:11px"></span>' +
      '<button id="__bdGo" style="margin-left:auto;background:#da3633;color:#fff;border:0;' +
      'border-radius:6px;padding:5px 14px;font-size:12px;cursor:pointer">删除选中</button>' +
      '</div>';
    document.body.appendChild(p);

    $('__bdClose').onclick = function () { open = false; p.style.display = 'none'; };
    $('__bdQ').addEventListener('input', function () { query = this.value.trim(); render(); });
    $('__bdAll').onclick = function () {
      visible().forEach(function (t) { picked[t.job] = true; });
      render();
    };
    $('__bdNone').onclick = function () { picked = {}; render(); };
    $('__bdGo').onclick = function () { doDelete(this); };
    ['obj', 'tsr', 'gnd'].forEach(function (m) {
      var b = document.createElement('span');
      b.textContent = m.toUpperCase();
      b.dataset.m = m;
      b.style.cssText = 'cursor:pointer;font-size:10.5px;padding:2px 7px;border-radius:4px;' +
        'border:1px solid #30363d;color:#8b949e';
      b.onclick = function () { mod = m; picked = {}; load(); };
      $('__bdTabs').appendChild(b);
    });
    return p;
  }

  function paintTabs() {
    Array.prototype.forEach.call($('__bdTabs').children, function (b) {
      var on = b.dataset.m === mod;
      b.style.background = on ? '#1f6feb' : 'transparent';
      b.style.color = on ? '#fff' : '#8b949e';
      b.style.borderColor = on ? '#1f6feb' : '#30363d';
    });
  }

  function visible() {
    var q = query.toLowerCase();
    return tasks.filter(function (t) {
      return !q || (t.job || '').toLowerCase().indexOf(q) >= 0 ||
        (t.source || '').toLowerCase().indexOf(q) >= 0;
    });
  }

  function fmtDur(sec) {
    if (sec == null || !isFinite(sec) || sec <= 0) return '-';
    var s = Math.round(sec);
    if (s < 60) return s + 's';
    var m = Math.floor(s / 60); s = s % 60;
    if (m < 60) return m + 'm' + (s ? s + 's' : '');
    var h = Math.floor(m / 60); m = m % 60;
    return h + 'h' + (m ? m + 'm' : '');
  }

  function render() {
    paintTabs();
    var list = $('__bdList');
    var vs = visible();
    if (!vs.length) {
      list.innerHTML = '<div style="padding:10px;color:#8b949e;font-size:11px">' +
        (tasks.length ? '无匹配任务' : '该模块暂无任务') + '</div>';
    } else {
      var html = '';
      vs.slice(0, 150).forEach(function (t) {
        var on = !!picked[t.job];
        html += '<label style="display:flex;align-items:center;gap:7px;padding:3px 5px;' +
          'border-radius:4px;cursor:pointer;font-size:11px;color:#c9d1d9">' +
          '<input type="checkbox" data-job="' + t.job + '" ' + (on ? 'checked' : '') +
          ' style="accent-color:#1f6feb">' +
          '<span style="font-family:monospace">' + t.job + '</span>' +
          '<span style="color:#8b949e;margin-left:auto;white-space:nowrap">' +
          (t.done || 0) + '/' + (t.frames || 0) + ' · ' + fmtDur(t.elapsed) + '</span></label>';
      });
      list.innerHTML = html;
      Array.prototype.forEach.call(list.querySelectorAll('input[data-job]'), function (cb) {
        cb.onchange = function () {
          if (cb.checked) picked[cb.dataset.job] = true; else delete picked[cb.dataset.job];
          updateCnt();
        };
      });
    }
    updateCnt();
  }

  function updateCnt() {
    var n = Object.keys(picked).length;
    var el = $('__bdCnt');
    if (el) el.textContent = n ? ('已选 ' + n + ' 个') : '未选择';
    var go = $('__bdGo');
    if (go) go.disabled = !n;
  }

  function load() {
    var list = $('__bdList');
    if (list) list.innerHTML = '<div style="padding:10px;color:#8b949e;font-size:11px">加载中…</div>';
    fetch('/api/taskclip/list?module=' + encodeURIComponent(mod), { cache: 'no-store' })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        tasks = (d.tasks || []).filter(function (t) { return t.job; });
        render();
      })
      .catch(function (e) {
        if (list) list.innerHTML = '<div style="padding:10px;color:#f85149;font-size:11px">加载失败：' + e + '</div>';
      });
  }

  function doDelete(btn) {
    var jobs = Object.keys(picked);
    if (!jobs.length) return;
    if (!confirm('确认删除 ' + jobs.length + ' 个任务？\n产出目录与标注会一并删除，不可恢复。')) return;
    btn.disabled = true;
    btn.textContent = '删除中…';
    fetch('/api/task/delete_batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jobs: jobs })
    })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        btn.disabled = false;
        btn.textContent = '删除选中';
        if (!d.ok) { alert('删除失败：' + (d.error || '')); return; }
        (d.okJobs || []).forEach(function (x) { delete picked[x.job]; });
        tasks = tasks.filter(function (t) { return !(d.okJobs || []).some(function (x) { return x.job === t.job; }); });
        render();
        if (d.failed) {
          alert('已删除 ' + d.deleted + ' 个，失败 ' + d.failed + ' 个\n' +
            (d.failJobs || []).slice(0, 5).map(function (x) { return x.job + '：' + x.error; }).join('\n'));
        } else {
          var el = $('__bdCnt');
          if (el) el.textContent = '已删除 ' + d.deleted + ' 个';
        }
      })
      .catch(function (e) {
        btn.disabled = false;
        btn.textContent = '删除选中';
        alert('请求失败：' + e);
      });
  }

  function toggle() {
    var p = panel();
    open = !open;
    p.style.display = open ? 'flex' : 'none';
    if (open) load();
  }

  // 入口：任务中心右上角加一个小按钮（不碰表格本身）
  function ensureEntry() {
    if ($('__bdEntry')) return;
    var host = null;
    var nodes = document.querySelectorAll('div,span');
    for (var i = 0; i < nodes.length; i++) {
      var t = (nodes[i].textContent || '').trim();
      if (t.indexOf('任务记录') === 0 && t.length < 30 && nodes[i].getClientRects().length) {
        host = nodes[i].parentElement;
        break;
      }
    }
    if (!host) return;
    var b = document.createElement('button');
    b.id = '__bdEntry';
    b.textContent = '批量删除';
    b.style.cssText = 'margin-left:auto;background:#21262d;color:#c9d1d9;border:1px solid #30363d;' +
      'border-radius:6px;padding:3px 10px;font-size:11px;cursor:pointer';
    b.onclick = toggle;
    host.appendChild(b);
  }


  // TEXT-ONLY-ELAPSED: 只改「耗时」单元格文字，不动结构、不动列宽（避免表格跳动）
  var elapsedMap = {};
  function loadElapsed() {
    var map = {};
    var left = 3;
    ['obj', 'tsr', 'gnd'].forEach(function (m) {
      fetch('/api/taskclip/list?module=' + m, { cache: 'no-store' })
        .then(function (r) { return r.json(); })
        .then(function (d) {
          (d.tasks || []).forEach(function (t) {
            if (t.job && t.elapsed != null) map[t.job] = t.elapsed;
          });
        })
        .catch(function () {})
        .then(function () { if (--left <= 0) { elapsedMap = map; fill(); } });
    });
  }
  function fill() {
    var tbl = null;
    var ts = document.querySelectorAll('table');
    for (var i = 0; i < ts.length; i++) {
      var h = (ts[i].tHead && ts[i].tHead.textContent) || '';
      if (h.indexOf('任务ID') >= 0 && ts[i].getClientRects().length) { tbl = ts[i]; break; }
    }
    if (!tbl || !tbl.tHead) return;
    var heads = Array.prototype.map.call(tbl.tHead.rows[0].cells, function (c) {
      return (c.textContent || '').trim();
    });
    var idx = heads.indexOf('耗时');
    if (idx < 0) return;
    Array.prototype.forEach.call(tbl.tBodies[0].rows, function (tr) {
      var m = (tr.cells[2] ? tr.cells[2].textContent : '').match(
        /(?:objtask|gndtask)_\d{8}_\d{6}_[0-9a-f]{4,8}|[A-Z]{2}_\d{8}_\d{6}_[0-9a-f]{4,8}/);
      if (!m) return;
      var cell = tr.cells[idx];
      if (!cell) return;
      var cur = (cell.textContent || '').trim();
      if (cur && cur !== '-') return;
      var v = elapsedMap[m[0]];
      if (v != null) cell.textContent = fmtDur(v);
    });
  }
  loadElapsed();
  setInterval(loadElapsed, 30000);
  new MutationObserver(function () { setTimeout(fill, 300); })
    .observe(document.body, { childList: true, subtree: true });


  // CSS-TH-WIDTH: 固定布局下由 th 宽度决定列宽，纯样式生效、不产生 DOM 抖动
  (function injectWidthCSS() {
    if (document.getElementById('__bdWidthCSS')) return;
    var st = document.createElement('style');
    st.id = '__bdWidthCSS';
    st.textContent = [
      'table th:nth-child(1),div table th:nth-child(1){width:54px!important;min-width:54px!important}',
      'table th:nth-child(2),div table th:nth-child(2){width:48px!important;min-width:48px!important}',
      'table th:nth-child(6),div table th:nth-child(6){width:92px!important;min-width:92px!important}',
      'table th:nth-child(7),div table th:nth-child(7){width:76px!important;min-width:76px!important}',
      'table th:nth-child(8),div table th:nth-child(8){width:112px!important;min-width:112px!important}',
      'table th:nth-child(9),div table th:nth-child(9){width:72px!important;min-width:72px!important}',
      'table td:nth-child(7){white-space:nowrap!important;font-family:monospace}'
    ].join('\n');
    document.head.appendChild(st);
  })();

  setInterval(ensureEntry, 2000);
  new MutationObserver(function () { setTimeout(ensureEntry, 200); })
    .observe(document.body, { childList: true, subtree: true });
  document.addEventListener('DOMContentLoaded', ensureEntry);
})();
