/* Delivery path browser: browse network shares (/mnt) and pick a folder */
(function () {
  'use strict';

  var cur = '';

  function el(tag, css, html) {
    var e = document.createElement(tag);
    if (css) e.style.cssText = css;
    if (html !== undefined) e.innerHTML = html;
    return e;
  }

  function modal() {
    var m = document.getElementById('__dlgBrowse');
    if (m) return m;
    m = el('div', 'position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:99998;' +
      'display:none;align-items:center;justify-content:center');
    m.id = '__dlgBrowse';
    m.innerHTML =
      '<div style="width:760px;max-height:76vh;display:flex;flex-direction:column;' +
      'background:#0d1117;border:1px solid #30363d;border-radius:10px;overflow:hidden">' +
      '<div style="display:flex;align-items:center;gap:8px;padding:12px 14px;border-bottom:1px solid #21262d">' +
      '<span style="color:#e2e8f0;font-size:13px;font-weight:600">选择交付目录</span>' +
      '<span id="__dlgPath" style="color:#8b949e;font-size:11px;font-family:monospace;flex:1;overflow:hidden;text-overflow:ellipsis"></span>' +
      '<span id="__dlgClose" style="cursor:pointer;color:#8b949e;font-size:16px">×</span>' +
      '</div>' +
      '<div id="__dlgRoots" style="display:flex;gap:8px;padding:10px 14px;border-bottom:1px solid #21262d"></div>' +
      '<div id="__dlgList" style="flex:1;overflow:auto;padding:6px 8px"></div>' +
      '<div style="display:flex;justify-content:flex-end;gap:8px;padding:10px 14px;border-top:1px solid #21262d">' +
      '<button id="__dlgCancel" style="background:#21262d;color:#c9d1d9;border:0;border-radius:6px;' +
      'padding:7px 16px;font-size:12px;cursor:pointer">取消</button>' +
      '<button id="__dlgPick" style="background:#238636;color:#fff;border:0;border-radius:6px;' +
      'padding:7px 16px;font-size:12px;cursor:pointer">选择此目录</button>' +
      '</div></div>';
    document.body.appendChild(m);
    m.addEventListener('click', function (e) { if (e.target === m) hide(); });
    m.querySelector('#__dlgClose').onclick = hide;
    m.querySelector('#__dlgCancel').onclick = hide;
    m.querySelector('#__dlgPick').onclick = pick;
    return m;
  }

  function hide() {
    var m = document.getElementById('__dlgBrowse');
    if (m) m.style.display = 'none';
  }

  function show() {
    var m = modal();
    m.style.display = 'flex';
    load('');
  }

  function pick() {
    var inp = document.getElementById('delivPath');
    if (inp && cur) {
      inp.value = cur;
      var btn = document.getElementById('delivCheck');
      if (btn) btn.click();
    }
    hide();
  }

  function load(path) {
    var m = modal();
    var list = m.querySelector('#__dlgList');
    var roots = m.querySelector('#__dlgRoots');
    list.innerHTML = '<div style="padding:10px;color:#8b949e;font-size:12px">加载中…</div>';
    fetch('/api/delivery/browse?path=' + encodeURIComponent(path || ''), { cache: 'no-store' })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (!d.ok) {
          list.innerHTML = '<div style="padding:10px;color:#f85149;font-size:12px">' +
            (d.error || '读取失败') + '</div>';
          return;
        }
        cur = d.win || d.path || '';
        m.querySelector('#__dlgPath').textContent = cur;
        roots.innerHTML = '';
        (d.roots || []).forEach(function (r) {
          var b = el('button', 'background:#161b22;border:1px solid #30363d;color:#58a6ff;' +
            'border-radius:5px;padding:4px 10px;font-size:11px;cursor:pointer');
          b.textContent = r.label;
          b.onclick = function () { load(r.path); };
          roots.appendChild(b);
        });
        var html = '';
        if (d.parent) {
          html += '<div class="__dlgRow" data-p="' + d.parent.replace(/"/g, '&quot;') + '" ' +
            'style="padding:7px 10px;cursor:pointer;border-radius:5px;color:#8b949e;font-size:12px">' +
            '⬆ 上一级</div>';
        }
        var dirs = d.dirs || [];
        if (!dirs.length && !d.parent) {
          html += '<div style="padding:10px;color:#8b949e;font-size:12px">该目录下没有子目录</div>';
        }
        dirs.forEach(function (x) {
          html += '<div class="__dlgRow" data-p="' + String(x.win).replace(/"/g, '&quot;') + '" ' +
            'style="padding:7px 10px;cursor:pointer;border-radius:5px;color:#c9d1d9;font-size:12px">' +
            '📁 ' + x.name + '</div>';
        });
        list.innerHTML = html;
        Array.prototype.forEach.call(list.querySelectorAll('.__dlgRow'), function (row) {
          row.onmouseenter = function () { row.style.background = '#161b22'; };
          row.onmouseleave = function () { row.style.background = 'transparent'; };
          row.onclick = function () {
            var p = row.getAttribute('data-p');
            if (row.textContent.indexOf('上一级') >= 0) { load(p); return; }
            load(p);
          };
        });
      })
      .catch(function (e) {
        list.innerHTML = '<div style="padding:10px;color:#f85149;font-size:12px">请求失败：' + e + '</div>';
      });
  }

  function bind() {
    var btn = document.getElementById('delivBrowse');
    if (!btn || btn.__bound) return;
    btn.__bound = true;
    btn.onclick = show;
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bind);
  } else {
    bind();
  }
  new MutationObserver(bind).observe(document.body, { childList: true, subtree: true });
  setInterval(bind, 3000);
})();
