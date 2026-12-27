(function () {
  var ROOT = location.pathname.replace(/[^\/]*$/, '');
  var PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.3/full/';
  window.__pagesRoot = ROOT;
  var realFetch = window.fetch.bind(window);
  var POOL = null;
  var ENGINE = null;      // Promise<handle> once boot starts
  var READY = null;       // handle once booted
  function safe(seg) { return encodeURIComponent(decodeURIComponent(seg).replace(/:/g, '__')); }
  // "<page url>/llm.md" (or /llms.md, /llm.txt, /llms.txt) on any trailing query value → that competition's md,
  // mirroring the server's suffix handling (a static host ignores the query, so redirect before the SPA boots).
  (function redirectLlmsSuffix() {
    var SUFFIX = /\/llms?\.(md|txt)$/i;
    var sp = new URLSearchParams(location.search), hit = false;
    sp.forEach(function (v) { if (SUFFIX.test(v)) hit = true; });
    if (!hit) return;
    var comp = (sp.get('comp') || '').replace(SUFFIX, '');
    location.replace(ROOT + (comp ? 'competitions/' + safe(encodeURIComponent(comp)) + '/llms.md' : 'llms.txt'));
  })();
  function mapPath(u) {
    var p = u.pathname, q = u.searchParams, m;
    if (p === '/api/competitions') return 'api/competitions/index.json';
    if ((m = p.match(/^\/(?:api\/)?competitions\/([^\/]+)\/llms?\.md$/))) {
      var t = q.get('template');
      return 'api/competitions/' + safe(m[1]) + '/' + (t ? 'llms_' + encodeURIComponent(t) : 'llms') + '.md';
    }
    if ((m = p.match(/^\/api\/competitions\/([^\/]+)$/))) return 'api/competitions/' + safe(m[1]) + '/index.json';
    if (p === '/api/agent/status') return 'api/agent/status.json';
    if (p === '/api/agent/traces') return 'api/agent/traces.json';
    if (p === '/api/ontology/graph') return 'api/ontology/graph.json';
    if (p === '/api/ontology/context') {
      var c = q.get('cid');
      return 'api/ontology/context/' + (c ? safe(encodeURIComponent(c)) : 'index') + '.json';
    }
    if (/^\/(llms?\.(txt|md))$/.test(p)) return p.slice(1);
    return null;
  }
  window.__pagesMap = function (url) {
    var u = new URL(url, location.origin);
    var mapped = mapPath(u);
    return mapped ? ROOT + mapped : url;
  };
  function json(obj, status) {
    return new Response(JSON.stringify(obj), { status: status || 200, headers: { 'Content-Type': 'application/json' } });
  }
  function banner(state, extra) {
    var el = document.getElementById('pagesEngineBanner');
    if (!el) return;
    var msg = {
      loading: '⏳ 브라우저 안에서 실제 엔진을 불러오는 중이에요 (첫 방문 30초~1분). 그동안은 저장된 화면으로 볼 수 있고, 질문 제출·분석·승인은 준비되면 바로 실행돼요.',
      ready: '✅ 엔진 준비 완료 — 질문 제출·분석·초안·승인이 이 브라우저 안에서 그대로 동작해요. (새로고침하면 처음 상태로 돌아가고, Gemini AI 판정은 키가 없어 빠져요.)',
      failed: '⚠️ 엔진을 불러오지 못해 읽기 전용으로 보여요. 새로고침해 다시 시도해 주세요.'
    }[state];
    el.textContent = msg + (extra ? ' (' + extra + ')' : '');
    el.style.background = state === 'ready' ? '#e8f7ee' : state === 'failed' ? '#fdecec' : '#fff7e0';
  }
  function loadScript(src) {
    return new Promise(function (ok, fail) {
      var s = document.createElement('script');
      s.src = src; s.onload = ok; s.onerror = function () { fail(new Error('load failed: ' + src)); };
      document.head.appendChild(s);
    });
  }
  function bootEngine() {
    if (ENGINE) return ENGINE;
    banner('loading');
    ENGINE = (async function () {
      await loadScript(PYODIDE + 'pyodide.js');
      var py = await window.loadPyodide({ indexURL: PYODIDE });
      await py.loadPackage(['numpy', 'scikit-learn', 'starlette', 'anyio', 'sniffio', 'idna', 'typing-extensions']);
      var zip = await (await realFetch(ROOT + 'engine/engine.zip')).arrayBuffer();
      py.unpackArchive(zip, 'zip', { extractDir: '/engine' });
      await py.runPythonAsync('import os, sys\nos.chdir("/engine")\nsys.path.insert(0, "/engine")\nimport pages_bridge');
      READY = py.pyimport('pages_bridge').handle;
      banner('ready');
      return READY;
    })().catch(function (e) {
      banner('failed', String(e && e.message || e).slice(0, 120));
      throw e;
    });
    return ENGINE;
  }
  window.__pagesBootEngine = bootEngine;
  async function viaEngine(handle, u, method, init) {
    var hdrs = {};
    new Headers((init && init.headers) || {}).forEach(function (v, k) { hdrs[k] = v; });
    var body = init && init.body != null ? String(init.body) : '';
    var raw = await handle(method, decodeURIComponent(u.pathname), u.pathname, u.search.replace(/^\?/, ''), body, JSON.stringify(hdrs));
    var r = JSON.parse(raw);
    var h = new Headers();
    (r.headers || []).forEach(function (kv) { if (kv[0].toLowerCase() !== 'content-length') h.append(kv[0], kv[1]); });
    return new Response(r.body, { status: r.status, headers: h });
  }
  async function pool(u) {
    if (!POOL) POOL = await (await realFetch(ROOT + 'api/agent/question-pool.json')).json();
    var q = u.searchParams, pf = q.get('platform') || 'all', route = q.get('route') || 'all';
    var cid = q.get('comp_id') || '', needle = (q.get('q') || '').trim().toLowerCase();
    var limit = parseInt(q.get('limit') || '200', 10) || 200;
    var items = (POOL.items || []).filter(function (it) {
      if (pf !== 'all' && it.platform !== pf) return false;
      if (cid && it.comp_id !== cid) return false;
      if (route !== 'all' && it.route !== route) return false;
      if (needle) {
        var hay = [it.comp_title, it.title, it.body, (it.concepts || []).join(' ')].join(' ').toLowerCase();
        if (hay.indexOf(needle) < 0) return false;
      }
      return true;
    });
    return json(Object.assign({}, POOL, { items: items.slice(0, limit), filtered_total: items.length }));
  }
  function snapshot(u) {
    if (u.pathname === '/api/agent/question-pool') return pool(u);
    var mapped = mapPath(u);
    if (!mapped) return Promise.resolve(json({ error: '이 화면은 엔진이 준비된 뒤에 동작해요.', read_only_demo: true }, 503));
    return realFetch(ROOT + mapped);
  }
  window.fetch = async function (input, init) {
    if (typeof input !== 'string') return realFetch(input, init);
    var u = new URL(input, location.origin);
    if (u.origin !== location.origin || !/^\/(api\/|competitions\/|llms?\.)/.test(u.pathname)) return realFetch(input, init);
    var method = ((init && init.method) || 'GET').toUpperCase();
    if (READY) return viaEngine(READY, u, method, init);
    if (method === 'GET') return snapshot(u);  // instant first paint while the engine boots
    try {
      return viaEngine(await bootEngine(), u, method, init);
    } catch (e) {
      return json({ error: '엔진을 불러오지 못해 이 기능은 동작하지 않아요. 새로고침해 다시 시도해 주세요.', read_only_demo: true }, 503);
    }
  };
  window.addEventListener('load', function () { setTimeout(bootEngine, 300); });
})();
