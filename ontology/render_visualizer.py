"""Generate a self-contained interactive Dual-Ontology HTML Visualizer.

Reads:
  - ontology/service_ontology.json           (Feature <-> Proposal bidirectional ontology)
  - ontology/domain_context_ontology.json    (Domain Context DB: 84 comps, 23 concepts, 973 rules, 278 gaps, 10 tacit)
  - ontology/experiment_ood_entailment_report.json (optional OOD 3-Arm benchmark)
  - ontology/domain_validation_report.json         (optional 4-mechanism ablation)

Writes:
  - ontology/visualizer.html (always, workspace copy)
  - Optional extra output path (e.g. $ORCA_CHAT_SCRATCH_DIR/ontology-explorer-v1.html)

Usage:
  python ontology/render_visualizer.py
  python ontology/render_visualizer.py --extra-out "$env:ORCA_CHAT_SCRATCH_DIR\\ontology-explorer-v1.html"
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import string
from typing import Any

ONT_DIR = Path(__file__).resolve().parent
SVC_PATH = ONT_DIR / "service_ontology.json"
DOM_PATH = ONT_DIR / "domain_context_ontology.json"
VAL_PATH = ONT_DIR / "domain_validation_report.json"
EXP_PATH = ONT_DIR / "experiment_ood_entailment_report.json"
DEFAULT_OUT = ONT_DIR / "visualizer.html"


def build_compact_payload() -> dict[str, Any]:
    svc = json.loads(SVC_PATH.read_text(encoding="utf-8"))
    dom = json.loads(DOM_PATH.read_text(encoding="utf-8"))
    val = json.loads(VAL_PATH.read_text(encoding="utf-8")) if VAL_PATH.exists() else {}
    exp = json.loads(EXP_PATH.read_text(encoding="utf-8")) if EXP_PATH.exists() else {}

    # Aggregate domain ontology compactly so HTML stays ~90KB (well under 512KB limit)
    rules_by_con: Counter = Counter()
    gaps_by_con: Counter = Counter()
    comp_rules: dict[str, list[dict[str, str]]] = defaultdict(list)
    comp_gaps: dict[str, list[str]] = defaultdict(list)
    comp_conflicts: dict[str, list[str]] = defaultdict(list)

    for r in dom.get("explicit_rules", []):
        rules_by_con[r["concept_id"]] += 1
        comp_rules[r["comp_id"]].append(
            {
                "c": r["concept_id"],
                "s": r["source_section"],
                "p": r["polarity"],
                "e": r["excerpt"][:100],
            }
        )
    for g in dom.get("rule_gaps", []):
        gaps_by_con[g["concept_id"]] += 1
        comp_gaps[g["comp_id"]].append(g["concept_id"])
    for hc in dom.get("human_corrections", []):
        if hc["kind"] == "announcement_conflict":
            comp_conflicts[hc["comp_id"]].append(hc.get("title", "")[:90])

    qa_by_con = {
        x["concept_id"]: x["qa_count"]
        for x in dom.get("quality_metrics", {}).get("top_concepts_by_qa_volume", [])
    }

    concepts = []
    for c in dom["entities"]["DomainConcept"]:
        cid = c["id"]
        concepts.append(
            {
                "id": cid,
                "category": c["category"],
                "name": c["name"],
                "default_gap_route": c["default_gap_route"],
                "rules": rules_by_con[cid],
                "gaps": gaps_by_con[cid],
                "qa": qa_by_con.get(cid, 0),
            }
        )

    # Top 24 most interesting competitions (conflicts + highest rule/gap density + Daker flagships)
    comps_all = dom["entities"]["Competition"]
    comps_sorted = sorted(
        comps_all,
        key=lambda c: (
            -(1 if c["id"] in {"dacon:235697", "dacon:236771", "daker:kic-ai-agent-competition", "daker:jeju-ai-bigdata-agent-challenge", "daker:dacon-human-in-the-loop-2026"} else 0),
            -c.get("lint_error_count", 0),
            -len(comp_gaps[c["id"]]),
            -len(comp_rules[c["id"]]),
        ),
    )
    comps_compact = [
        {
            "id": c["id"],
            "title": c["title"][:48],
            "platform": c["platform"],
            "comp_type": c["comp_type"],
            "lint_errors": c.get("lint_error_count", 0),
            "edits": c.get("post_launch_edit_count", 0),
            "rules": comp_rules[c["id"]],
            "gaps": comp_gaps[c["id"]],
            "conflicts": comp_conflicts[c["id"]],
        }
        for c in comps_sorted[:30]
    ]

    tacit_compact = [
        {
            "id": t["id"],
            "concept_id": t["concept_id"],
            "title": t["title"],
            "rule_statement": t["rule_statement"],
            "authority": t["authority"],
            "action_policy": t["action_policy"],
            "evidence_count": t["evidence_count"],
            "competition_count": t["competition_count"],
        }
        for t in dom.get("tacit_knowledge", [])
    ]

    ablation_compact = []
    if val.get("ablation"):
        for name, row in val["ablation"].items():
            ablation_compact.append(
                {
                    "name": name,
                    "gold_route": row["gold_route_acc"],
                    "safety": row["safety_rate"],
                    "fact": row["fact_grounding"],
                    "auto": row["auto_answer_rate"],
                }
            )

    ood_compact = {}
    if exp.get("ood_holdout_50"):
        ho = exp["ood_holdout_50"]
        ood_compact = {
            "arm0": ho["arm0"],
            "arm1": ho["arm1"],
            "arm2": ho["arm2"],
            "mcnemar": ho["mcnemar"],
        }

    return {
        "service": svc,
        "domain": {
            "quality": dom["quality_metrics"],
            "edges_summary": dom["edges_summary"],
            "comp_types": dict(Counter(c["comp_type"] for c in comps_all)),
            "concepts": concepts,
            "semantic_relations": dom.get("semantic_relations", []),
            "tacit": tacit_compact,
            "competitions": comps_compact,
            "total_competitions": len(comps_all),
        },
        "validation": {
            "ablation": ablation_compact,
            "ood": ood_compact,
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Dacon · Daker 온톨로지 인터랙티브 시각화</title>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", "Malgun Gothic", sans-serif);
    font-size: 13.5px;
    line-height: 1.5;
  }
  .tabs-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    border-bottom: 1px solid var(--border, #e2e8f0);
    padding-bottom: 10px;
    margin-bottom: 14px;
    align-items: center;
    justify-content: space-between;
  }
  .tab-group { display: flex; flex-wrap: wrap; gap: 6px; }
  .tab-btn {
    border: 1px solid var(--border, #cbd5e1);
    background: var(--secondary, #f1f5f9);
    color: var(--secondary-foreground, #334155);
    border-radius: var(--radius, 8px);
    padding: 7px 12px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, color 0.15s, border-color 0.15s;
  }
  .tab-btn:hover {
    background: var(--accent, #eff6ff);
    color: var(--accent-foreground, #1e3a8a);
  }
  .tab-btn.active {
    background: var(--primary, #2563eb);
    color: var(--primary-foreground, #ffffff);
    border-color: var(--primary, #2563eb);
  }
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }
  .kpi-card {
    background: var(--card, #f8fafc);
    color: var(--card-foreground, #0f172a);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 12px 14px;
  }
  .kpi-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--muted-foreground, #64748b);
    margin-bottom: 2px;
  }
  .kpi-val {
    font-size: 20px;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
  }
  .kpi-sub {
    font-size: 11px;
    color: var(--muted-foreground, #64748b);
  }
  .controls-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 12px;
  }
  .pill-btn {
    border: 1px solid var(--border, #cbd5e1);
    background: var(--card, #f8fafc);
    color: var(--foreground, #1e293b);
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
  }
  .pill-btn:hover {
    background: var(--accent, #eff6ff);
    color: var(--accent-foreground, #1d4ed8);
  }
  .pill-btn.active {
    background: var(--primary, #2563eb);
    color: var(--primary-foreground, #ffffff);
    border-color: var(--primary, #2563eb);
  }
  input.search-box, select.comp-picker {
    border: 1px solid var(--input, #cbd5e1);
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    border-radius: var(--radius, 8px);
    padding: 6px 10px;
    font-size: 12.5px;
  }
  .panel {
    background: var(--card, #f8fafc);
    color: var(--card-foreground, #0f172a);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 16px;
    min-width: 0;
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  .graph-wrap {
    overflow-x: auto;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 16px;
    margin-bottom: 12px;
  }
  svg.ont-svg {
    display: block;
    width: 100%;
    min-width: 960px;
    height: auto;
    user-select: none;
  }
  .node-g { cursor: pointer; transition: opacity 0.16s; }
  .node-g.dim { opacity: 0.16; }
  .edge-path { fill: none; transition: opacity 0.16s, stroke-width 0.16s; }
  .edge-path.dim { opacity: 0.05; }
  .edge-path.hi { opacity: 0.95; stroke-width: 2.2; }
  .inspector {
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 16px;
    min-width: 0;
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  .inspector code, .panel code {
    overflow-wrap: anywhere;
    word-break: break-all;
  }
  .inspector-hdr {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    border: 1px solid var(--border, #cbd5e1);
    background: var(--secondary, #f1f5f9);
    color: var(--secondary-foreground, #334155);
    max-width: 100%;
    white-space: normal;
    overflow-wrap: anywhere;
  }
  .badge-sec {
    background: var(--accent, #dbeafe);
    color: var(--accent-foreground, #1e40af);
    border-color: transparent;
  }
  .badge-planned {
    border-style: dashed;
    opacity: 0.85;
  }
  .grid-2 {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
    gap: 14px;
  }
  @media (max-width: 780px) {
    .grid-2 { grid-template-columns: 1fr; }
  }
  .concept-row {
    display: grid;
    grid-template-columns: minmax(0, 1.3fr) 90px 58px 58px;
    gap: 8px;
    align-items: center;
    padding: 7px 10px;
    border-radius: 7px;
    border: 1px solid transparent;
    cursor: pointer;
    font-size: 12px;
  }
  .concept-row:hover {
    background: var(--accent, #eff6ff);
    color: var(--accent-foreground, #1e3a8a);
  }
  .concept-row.active {
    background: var(--accent, #dbeafe);
    color: var(--accent-foreground, #1e3a8a);
    border-color: var(--primary, #2563eb);
  }
  .bar-track {
    height: 7px;
    background: var(--muted, #e2e8f0);
    border-radius: 999px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    border-radius: 999px;
  }
  .concept-row > div { min-width: 0; overflow-wrap: anywhere; word-break: break-word; }
  .tacit-card {
    border: 1px solid var(--border, #e2e8f0);
    background: var(--background, #ffffff);
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 8px;
    min-width: 0;
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  .tacit-card h4 { margin: 0 0 4px; font-size: 12.5px; }
  .tacit-card p { margin: 0; font-size: 11.8px; color: var(--muted-foreground, #475569); }
  .rel-list {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
  }
  .rel-chip {
    font-family: var(--font-mono, ui-monospace, SFMono-Regular, monospace);
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 6px;
    background: var(--muted, #f1f5f9);
    color: var(--foreground, #0f172a);
    border: 1px solid var(--border, #e2e8f0);
    cursor: pointer;
    max-width: 100%;
    white-space: normal;
    text-align: left;
    overflow-wrap: anywhere;
  }
  .rel-chip:hover {
    background: var(--accent, #eff6ff);
    color: var(--accent-foreground, #1e3a8a);
  }
  .hidden { display: none !important; }
  .section-title {
    margin: 0 0 8px;
    font-size: 14px;
    font-weight: 700;
  }
  .muted { color: var(--muted-foreground, #64748b); font-size: 12px; }
  table.val-tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    margin-top: 8px;
  }
  table.val-tbl th, table.val-tbl td {
    padding: 7px 8px;
    border-bottom: 1px solid var(--border, #e2e8f0);
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
  table.val-tbl th:first-child, table.val-tbl td:first-child { text-align: left; }
  table.val-tbl th { color: var(--muted-foreground, #64748b); font-weight: 700; }
  .comp-rule-item {
    padding: 6px 8px;
    border-left: 3px solid var(--chart-1, #2563eb);
    background: var(--background, #ffffff);
    border-radius: 4px;
    margin-bottom: 6px;
    font-size: 11.8px;
  }
  .comp-gap-item {
    padding: 6px 8px;
    border-left: 3px solid var(--chart-4, #f59e0b);
    background: var(--background, #ffffff);
    border-radius: 4px;
    margin-bottom: 6px;
    font-size: 11.8px;
  }
  .comp-conf-item {
    padding: 6px 8px;
    border-left: 3px solid var(--destructive, #dc2626);
    background: var(--background, #ffffff);
    border-radius: 4px;
    margin-bottom: 6px;
    font-size: 11.8px;
  }
</style>
</head>
<body>

<div class="tabs-bar">
  <div class="tab-group" role="tablist">
    <button class="tab-btn active" onclick="switchTab('service', this)">1. 기능 ⇔ 기획서 추적 온톨로지</button>
    <button class="tab-btn" onclick="switchTab('domain', this)">2. 도메인 컨텍스트 DB (84대회)</button>
    <button class="tab-btn" onclick="switchTab('eval', this)">3. OOD Hold-out · Ablation 검증</button>
  </div>
  <span class="muted" id="topMeta"></span>
</div>

<!-- ==================== TAB 1: SERVICE ONTOLOGY ==================== -->
<section id="tab-service">
  <div class="kpi-strip" id="svcKpis"></div>

  <div class="controls-row">
    <button class="pill-btn active" onclick="setSvcFilter('all', this)">전체 보기</button>
    <button class="pill-btn" onclick="setSvcFilter('implemented', this)">구현 완료 (Implemented)</button>
    <button class="pill-btn" onclick="setSvcFilter('planned', this)">차기 예정 (Planned)</button>
    <input class="search-box" id="svcSearch" type="search" placeholder="노드 ID·제목 검색 (예: CAP-15, SEC-04, API-08)…" oninput="renderSvcGraph()" />
    <button class="pill-btn" onclick="clearSvcSelection()">선택 해제</button>
  </div>

  <div class="graph-wrap">
    <svg id="svcSvg" class="ont-svg" viewBox="0 0 1100 680" aria-label="기능-기획서 양방향 추적 온톨로지 그래프"></svg>
  </div>

  <div class="inspector" id="svcInspector">
    <div class="inspector-hdr">
      <strong style="font-size:14px;">노드를 클릭하면 양방향 영향도(기능 ⇔ API/UI/AI ⇔ 기획서 섹션)를 실시간 추적합니다.</strong>
      <span class="muted">점선 테두리 = Phase 4 예정(planned)</span>
    </div>
    <div class="rel-list" id="svcQuickPicks"></div>
  </div>
</section>

<!-- ==================== TAB 2: DOMAIN CONTEXT ONTOLOGY ==================== -->
<section id="tab-domain" class="hidden">
  <div class="kpi-strip" id="domKpis"></div>

  <div class="grid-2">
    <div class="panel">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
        <h3 class="section-title" style="margin:0;">23개 도메인 개념 (Q&amp;A 빈도 · 명시규칙 · 누락 갭)</h3>
        <div style="display:flex;gap:4px;flex-wrap:wrap;" id="domCatFilters"></div>
      </div>
      <div class="concept-row" style="font-weight:700;color:var(--muted-foreground,#64748b);cursor:default;">
        <span>개념명 / 카테고리</span><span>Q&amp;A 빈도</span><span style="text-align:right;">명시규칙</span><span style="text-align:right;">누락 갭</span>
      </div>
      <div id="domConceptList" style="max-height:460px;overflow-y:auto;"></div>
    </div>

    <div style="display:flex;flex-direction:column;gap:14px;">
      <div class="panel">
        <h3 class="section-title">10대 암묵지 (운영진 답변 390건 채굴) &amp; 의미 함의</h3>
        <div id="domTacitList" style="max-height:245px;overflow-y:auto;"></div>
      </div>

      <div class="panel">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
          <h3 class="section-title" style="margin:0;">대회별 Context DB 탐색기</h3>
          <select id="domCompSelect" class="comp-picker" onchange="renderCompContext()" style="max-width:290px;"></select>
        </div>
        <div id="domCompDetail" style="max-height:220px;overflow-y:auto;"></div>
      </div>
    </div>
  </div>
</section>

<!-- ==================== TAB 3: VALIDATION CHARTS ==================== -->
<section id="tab-eval" class="hidden">
  <div class="kpi-strip" id="evalKpis"></div>
  <div class="grid-2">
    <div class="panel">
      <h3 class="section-title">미관측 19개 대회 OOD Hold-out 50건 (3-Arm 비교)</h3>
      <p class="muted" style="margin-top:0;">이진 판정(자동응답 vs 사람)과 사람 필요 건 안전율에서 통계적 유의성 입증 (McNemar p = 0.0075)</p>
      <svg id="oodSvg" style="width:100%;height:auto;display:block;" viewBox="0 0 500 240"></svg>
      <div id="oodSummaryNote" class="muted" style="margin-top:8px;"></div>
    </div>

    <div class="panel">
      <h3 class="section-title">4-메커니즘 Ablation Study (495 Q&amp;As + 30 Gold)</h3>
      <p class="muted" style="margin-top:0;">각 메커니즘을 하나씩 제거했을 때 손실되는 지표 — 4개 모두 직교(Orthogonal) 역할 확인</p>
      <div id="ablationTableWrap"></div>
    </div>
  </div>
</section>

<script>
const DATA = __PAYLOAD_JSON__;

function cssVar(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function getPalette() {
  return {
    c1: cssVar('--chart-1', '#2563eb'),
    c2: cssVar('--chart-2', '#10b981'),
    c3: cssVar('--chart-3', '#8b5cf6'),
    c4: cssVar('--chart-4', '#f59e0b'),
    c5: cssVar('--chart-5', '#ec4899'),
    fg: cssVar('--foreground', '#171717'),
    mutedFg: cssVar('--muted-foreground', '#64748b'),
    card: cssVar('--card', '#f8fafc'),
    bg: cssVar('--background', '#ffffff'),
    border: cssVar('--border', '#cbd5e1'),
    danger: cssVar('--destructive', '#dc2626'),
  };
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

function switchTab(id, btn) {
  ['service', 'domain', 'eval'].forEach(t => {
    document.getElementById('tab-' + t).classList.toggle('hidden', t !== id);
  });
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  if (id === 'eval') renderEvalCharts();
}

/* ==================== TAB 1: SERVICE ONTOLOGY GRAPH ==================== */
const SVC = DATA.service;
const SVC_INDEX = {};
Object.entries(SVC.nodes).forEach(([ntype, arr]) => {
  arr.forEach(n => { SVC_INDEX[n.id] = { ...n, _type: ntype }; });
});
const SVC_FWD = {};
const SVC_REV = {};
SVC.edges.forEach(e => {
  (SVC_FWD[e.from] = SVC_FWD[e.from] || []).push(e);
  (SVC_REV[e.to] = SVC_REV[e.to] || []).push(e);
});

let SVC_FILTER = 'all';
let SVC_SELECTED = null;

function setSvcFilter(f, btn) {
  SVC_FILTER = f;
  document.querySelectorAll('#tab-service .controls-row .pill-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderSvcGraph();
}

function clearSvcSelection() {
  SVC_SELECTED = null;
  document.getElementById('svcSearch').value = '';
  renderSvcGraph();
  renderSvcInspector(null);
}

function getConnectedSet(startId) {
  const nodes = new Set([startId]);
  const edges = new Set();
  // 1-hop both directions + 2-hop toward ProposalSection / Feature / Capability
  const queue = [[startId, 0]];
  while (queue.length) {
    const [cur, depth] = queue.shift();
    if (depth >= 2) continue;
    (SVC_FWD[cur] || []).forEach(e => {
      if (depth === 0 || SVC_INDEX[e.to]?._type === 'ProposalSection' || SVC_INDEX[e.to]?._type === 'MetricGate') {
        edges.add(e.from + '|' + e.rel + '|' + e.to);
        if (!nodes.has(e.to)) { nodes.add(e.to); queue.push([e.to, depth + 1]); }
      }
    });
    (SVC_REV[cur] || []).forEach(e => {
      if (depth === 0 || SVC_INDEX[e.from]?._type === 'Feature' || SVC_INDEX[e.from]?._type === 'Capability') {
        edges.add(e.from + '|' + e.rel + '|' + e.to);
        if (!nodes.has(e.from)) { nodes.add(e.from); queue.push([e.from, depth + 1]); }
      }
    });
  }
  return { nodes, edges };
}

function initSvcHeader() {
  const totalNodes = Object.keys(SVC_INDEX).length;
  const caps = SVC.nodes.Capability || [];
  const imp = caps.filter(c => c.status === 'implemented').length;
  const pln = caps.filter(c => c.status === 'planned').length;
  document.getElementById('topMeta').textContent =
    `거버넌스 ${totalNodes}노드·${SVC.edges.length}엣지 | 도메인 Context DB ${DATA.domain.edges_summary.total_edges.toLocaleString()}엣지`;

  const kpis = [
    { l: '기획서 섹션', v: (SVC.nodes.ProposalSection || []).length, s: 'SEC-01 ~ SEC-08' },
    { l: '핵심 / 세부 기능', v: `${(SVC.nodes.Feature||[]).length} / ${caps.length}`, s: `구현 ${imp} · 예정 ${pln}` },
    { l: 'API · UI · AI', v: `${(SVC.nodes.APIEndpoint||[]).length} · ${(SVC.nodes.UISurface||[]).length} · ${(SVC.nodes.AIAgentComponent||[]).length}`, s: '코드·화면 1:1 매핑' },
    { l: 'CI 검증 게이트', v: (SVC.nodes.MetricGate || []).length, s: 'KPI-01 ~ KPI-07' },
    { l: '총 그래프 엣지', v: SVC.edges.length, s: '양방향 추적 링크' },
  ];
  document.getElementById('svcKpis').innerHTML = kpis.map(k =>
    `<div class="kpi-card"><div class="kpi-label">${k.l}</div><div class="kpi-val">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`
  ).join('');

  const picks = ['FEAT-01', 'FEAT-02', 'FEAT-03', 'CAP-15', 'AI-07', 'SEC-03', 'SEC-04', 'SEC-08', 'KPI-07'];
  document.getElementById('svcQuickPicks').innerHTML =
    '<span class="muted" style="align-self:center;">빠른 탐색:</span>' +
    picks.filter(id => SVC_INDEX[id]).map(id =>
      `<button class="rel-chip" onclick="selectSvcNode('${id}')">${id} · ${esc((SVC_INDEX[id].title || SVC_INDEX[id].metric || '').slice(0,18))}</button>`
    ).join('');
}

function selectSvcNode(id) {
  SVC_SELECTED = (SVC_SELECTED === id) ? null : id;
  renderSvcGraph();
  renderSvcInspector(SVC_SELECTED);
}

function renderSvcGraph() {
  const pal = getPalette();
  const typeColor = {
    ProposalSection: pal.c1,
    Problem: pal.danger,
    Feature: pal.c3,
    Capability: pal.c2,
    AIAgentComponent: pal.c5,
    APIEndpoint: pal.c1,
    UISurface: pal.c4,
    Scenario: pal.c3,
    MetricGate: pal.c2,
  };

  function fitSvgLabel(str, maxPx) {
    let px = 0;
    let out = '';
    for (const ch of String(str || '')) {
      const w = /[\u1100-\u11FF\u3130-\u318F\uAC00-\uD7AF\u4E00-\u9FFF]/.test(ch) ? 9.8 : 5.8;
      if (px + w > maxPx - 9) return out + '…';
      px += w;
      out += ch;
    }
    return out;
  }

  const columns = [
    { title: '기획서 & 문제 (SEC · PROB)', x: 14, w: 214, ids: [...(SVC.nodes.ProposalSection||[]).map(n=>n.id), ...(SVC.nodes.Problem||[]).map(n=>n.id)] },
    { title: '핵심 기능 · 시나리오 · KPI', x: 256, w: 204, ids: [...(SVC.nodes.Feature||[]).map(n=>n.id), ...(SVC.nodes.Scenario||[]).map(n=>n.id), ...(SVC.nodes.MetricGate||[]).map(n=>n.id)] },
    { title: '세부 기능 (CAP-01~17)', x: 488, w: 228, ids: (SVC.nodes.Capability||[]).map(n=>n.id) },
    { title: 'AI · UI 레이어', x: 744, w: 208, ids: [...(SVC.nodes.AIAgentComponent||[]).map(n=>n.id), ...(SVC.nodes.UISurface||[]).map(n=>n.id)] },
    { title: 'REST API (18 Routes)', x: 980, w: 226, ids: (SVC.nodes.APIEndpoint||[]).map(n=>n.id) },
  ];

  const pos = {};
  const maxRows = Math.max(...columns.map(c => c.ids.length));
  const rowH = 34;
  const topPad = 40;
  const svgH = Math.max(540, topPad + maxRows * rowH + 20);
  const svg = document.getElementById('svcSvg');
  svg.setAttribute('viewBox', `0 0 1220 ${svgH}`);

  columns.forEach(col => {
    const gap = (svgH - topPad - 18) / Math.max(1, col.ids.length);
    col.ids.forEach((id, i) => {
      pos[id] = { x: col.x, y: topPad + i * gap, w: col.w, h: Math.min(27, gap - 5) };
    });
  });

  const q = (document.getElementById('svcSearch').value || '').trim().toLowerCase();
  let hiNodes = null;
  let hiEdges = null;
  if (SVC_SELECTED && SVC_INDEX[SVC_SELECTED]) {
    const conn = getConnectedSet(SVC_SELECTED);
    hiNodes = conn.nodes;
    hiEdges = conn.edges;
  } else if (q) {
    hiNodes = new Set();
    Object.values(SVC_INDEX).forEach(n => {
      const hay = `${n.id} ${n.title||''} ${n.path||''} ${n.metric||''}`.toLowerCase();
      if (hay.includes(q)) hiNodes.add(n.id);
    });
    hiEdges = new Set();
  } else if (SVC_FILTER !== 'all') {
    hiNodes = new Set();
    (SVC.nodes.Capability || []).forEach(c => {
      if (c.status === SVC_FILTER) {
        hiNodes.add(c.id);
        (SVC_FWD[c.id] || []).forEach(e => hiNodes.add(e.to));
        (SVC_REV[c.id] || []).forEach(e => hiNodes.add(e.from));
      }
    });
    hiEdges = new Set();
  }

  let out = '';
  // Column headers
  columns.forEach(col => {
    out += `<text x="${col.x + col.w/2}" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="${pal.mutedFg}">${esc(col.title)}</text>`;
  });

  // Edges
  SVC.edges.forEach(e => {
    const a = pos[e.from], b = pos[e.to];
    if (!a || !b) return;
    const key = e.from + '|' + e.rel + '|' + e.to;
    const isHi = hiEdges ? hiEdges.has(key) : (hiNodes ? (hiNodes.has(e.from) && hiNodes.has(e.to)) : false);
    const isDim = (hiNodes !== null) && !isHi;
    const leftToRight = a.x <= b.x;
    const x1 = leftToRight ? a.x + a.w : a.x;
    const x2 = leftToRight ? b.x : b.x + b.w;
    const y1 = a.y + a.h / 2;
    const y2 = b.y + b.h / 2;
    const cx = (x1 + x2) / 2;
    const stroke = isHi ? (typeColor[SVC_INDEX[e.from]._type] || pal.c1) : pal.border;
    const op = isDim ? 0.04 : (isHi ? 0.9 : 0.25);
    const sw = isHi ? 2.1 : 1.0;
    out += `<path class="edge-path" d="M${x1},${y1} C${cx},${y1} ${cx},${y2} ${x2},${y2}" stroke="${stroke}" stroke-opacity="${op}" stroke-width="${sw}" />`;
  });

  // Clip paths so text can never physically overflow a node rect
  let defs = '<defs>';
  let clipIdx = 0;
  const clipById = {};
  Object.entries(pos).forEach(([id, p]) => {
    const cid = 'nc_' + (clipIdx++);
    clipById[id] = cid;
    defs += `<clipPath id="${cid}"><rect x="${p.x + 7}" y="${p.y}" width="${p.w - 12}" height="${p.h}" /></clipPath>`;
  });
  defs += '</defs>';
  out = defs + out;

  // Nodes
  Object.entries(pos).forEach(([id, p]) => {
    const n = SVC_INDEX[id];
    const col = typeColor[n._type] || pal.c1;
    const isSel = SVC_SELECTED === id;
    const isDim = hiNodes !== null && !hiNodes.has(id);
    const isPlanned = n.status === 'planned';
    const rawLbl = n.title || n.path || n.metric || id;
    const idOffset = Math.max(46, id.length * 6.4 + 12);
    const availPx = Math.max(40, p.w - idOffset - 10);
    const shortLbl = fitSvgLabel(rawLbl, availPx);
    const fill = isSel ? col : pal.bg;
    const txtColor = isSel ? '#ffffff' : pal.fg;
    const dash = isPlanned ? 'stroke-dasharray="4 3"' : '';
    out += `<g class="node-g ${isDim ? 'dim' : ''}" onclick="selectSvcNode('${id}')">
      <title>${esc(id)} — ${esc(rawLbl)}</title>
      <rect x="${p.x}" y="${p.y}" width="${p.w}" height="${p.h}" rx="6" fill="${fill}" stroke="${col}" stroke-width="${isSel ? 2.2 : 1.3}" ${dash} />
      <rect x="${p.x}" y="${p.y}" width="5" height="${p.h}" rx="2" fill="${col}" />
      <g clip-path="url(#${clipById[id]})">
        <text x="${p.x + 10}" y="${p.y + p.h * 0.66}" font-size="10" font-weight="700" fill="${isSel ? '#fff' : col}">${esc(id)}</text>
        <text x="${p.x + idOffset}" y="${p.y + p.h * 0.66}" font-size="10" fill="${txtColor}">${esc(shortLbl)}</text>
      </g>
    </g>`;
  });

  svg.innerHTML = out;
}

function renderSvcInspector(id) {
  const box = document.getElementById('svcInspector');
  if (!id || !SVC_INDEX[id]) {
    box.innerHTML = `<div class="inspector-hdr"><strong style="font-size:13.5px;">노드를 클릭하면 양방향 영향도(기능 ⇔ API/UI/AI ⇔ 기획서 섹션)를 실시간 추적합니다.</strong><span class="muted">점선 = Phase 4 예정(planned)</span></div><div class="rel-list" id="svcQuickPicks"></div>`;
    initSvcHeader();
    return;
  }
  const n = SVC_INDEX[id];
  const conn = getConnectedSet(id);
  const secs = [...conn.nodes].filter(x => SVC_INDEX[x]._type === 'ProposalSection').sort();
  const outEdges = SVC_FWD[id] || [];
  const inEdges = SVC_REV[id] || [];

  const metaParts = [];
  if (n.status) metaParts.push(`<span class="badge ${n.status==='planned'?'badge-planned':''}">${esc(n.status)} · ${esc(n.phase||'')}</span>`);
  if (n.method && n.path) metaParts.push(`<span class="badge">${esc(n.method)} ${esc(n.path)}</span>`);
  if (n.current !== undefined) metaParts.push(`<span class="badge">현재 ${Math.round(n.current*1000)/10}% / 게이트 ${Math.round(n.ci_gate*1000)/10}%</span>`);

  const codeRefs = n.code_refs ? n.code_refs : (n.code_ref ? [n.code_ref] : (n.handler ? [n.handler] : []));
  const domIds = n.dom_ids || [];

  box.innerHTML = `
    <div class="inspector-hdr">
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <span class="badge badge-sec">${esc(n._type)}</span>
        <strong style="font-size:15px;">${esc(n.id)} — ${esc(n.title || n.path || n.metric)}</strong>
        ${metaParts.join('')}
      </div>
      <button class="pill-btn" onclick="clearSvcSelection()">닫기</button>
    </div>
    ${codeRefs.length ? `<div class="muted" style="margin-bottom:6px;"><strong>코드 매핑:</strong> ${codeRefs.map(r => `<code>${esc(r)}</code>`).join(', ')}</div>` : ''}
    ${domIds.length ? `<div class="muted" style="margin-bottom:6px;"><strong>UI DOM ID:</strong> ${domIds.slice(0,10).map(d => `<code>#${esc(d)}</code>`).join(' ')}${domIds.length>10?' …':''}</div>` : ''}
    ${n.evidence ? `<div class="muted" style="margin-bottom:6px;"><strong>실측 근거:</strong> ${esc(n.evidence)}</div>` : ''}
    <div style="margin-top:8px;">
      <strong style="font-size:12px;">영향받는 기획서 섹션:</strong>
      <div class="rel-list">
        ${secs.length ? secs.map(s => `<button class="rel-chip badge-sec" onclick="selectSvcNode('${s}')">${s} ${esc(SVC_INDEX[s].title)}</button>`).join('') : '<span class="muted">없음</span>'}
      </div>
    </div>
    <div class="grid-2" style="margin-top:10px;">
      <div>
        <strong style="font-size:12px;">정방향 관계 (${outEdges.length})</strong>
        <div class="rel-list">
          ${outEdges.map(e => `<button class="rel-chip" onclick="selectSvcNode('${e.to}')">--${esc(e.rel)}--> ${esc(e.to)}</button>`).join('') || '<span class="muted">없음</span>'}
        </div>
      </div>
      <div>
        <strong style="font-size:12px;">역방향 관계 (${inEdges.length})</strong>
        <div class="rel-list">
          ${inEdges.map(e => `<button class="rel-chip" onclick="selectSvcNode('${e.from}')"><--${esc(e.rel)}-- ${esc(e.from)}</button>`).join('') || '<span class="muted">없음</span>'}
        </div>
      </div>
    </div>
  `;
}

/* ==================== TAB 2: DOMAIN CONTEXT DB ==================== */
const DOM = DATA.domain;
let DOM_CAT = 'ALL';
let DOM_SELECTED_CON = null;

function initDomainTab() {
  const qm = DOM.quality;
  const kpis = [
    { l: '분석 대회 / Q&A', v: `${qm.competitions_analyzed} / ${qm.pure_qa_analyzed}`, s: `운영진 답변 ${qm.staff_answered_analyzed}건` },
    { l: 'Q&A 개념 커버리지', v: `${qm.qa_concept_coverage_pct}%`, s: 'v1 39.0% → v2 66.9%' },
    { l: '공고 명시규칙', v: qm.explicit_rules_extracted, s: `대회당 평균 ${qm.avg_explicit_rules_per_comp}건` },
    { l: '공고 누락 갭', v: qm.rule_gaps_detected, s: 'RuleGap 구조 감지' },
    { l: '암묵지 · 사람정정', v: `${qm.tacit_knowledge_rules} · ${qm.human_corrections_captured.total}`, s: `충돌 ${qm.human_corrections_captured.announcement_conflicts} · 사후수정 ${qm.human_corrections_captured.post_launch_edits} · 정정 ${qm.human_corrections_captured.staff_corrections}` },
  ];
  document.getElementById('domKpis').innerHTML = kpis.map(k =>
    `<div class="kpi-card"><div class="kpi-label">${k.l}</div><div class="kpi-val">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`
  ).join('');

  const cats = ['ALL', ...new Set(DOM.concepts.map(c => c.category))];
  document.getElementById('domCatFilters').innerHTML = cats.map((cat, idx) =>
    `<button class="pill-btn ${idx===0?'active':''}" onclick="setDomCat('${cat}', this)">${cat === 'ALL' ? '전체' : cat.split('/')[0]}</button>`
  ).join('');

  const sel = document.getElementById('domCompSelect');
  sel.innerHTML = DOM.competitions.map(c =>
    `<option value="${esc(c.id)}">[${c.platform}] ${esc(c.title)} (규칙${c.rules.length}/갭${c.gaps.length}${c.lint_errors?`/충돌${c.lint_errors}`:''})</option>`
  ).join('');

  renderDomConcepts();
  renderDomTacit();
  renderCompContext();
}

function setDomCat(cat, btn) {
  DOM_CAT = cat;
  document.querySelectorAll('#domCatFilters .pill-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderDomConcepts();
}

function selectDomConcept(cid) {
  DOM_SELECTED_CON = (DOM_SELECTED_CON === cid) ? null : cid;
  renderDomConcepts();
  renderDomTacit();
}

function renderDomConcepts() {
  const pal = getPalette();
  const list = DOM.concepts
    .filter(c => DOM_CAT === 'ALL' || c.category === DOM_CAT)
    .sort((a, b) => (b.qa - a.qa) || (b.rules - a.rules));
  const maxQa = Math.max(1, ...DOM.concepts.map(c => c.qa));
  document.getElementById('domConceptList').innerHTML = list.map(c => {
    const pct = Math.round((c.qa / maxQa) * 100);
    const active = DOM_SELECTED_CON === c.id ? 'active' : '';
    return `<div class="concept-row ${active}" onclick="selectDomConcept('${c.id}')">
      <div><strong>${esc(c.name)}</strong><div class="muted" style="font-size:10.5px;">${esc(c.id)} · ${esc(c.category)}</div></div>
      <div><div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${pal.c1};"></div></div><div class="muted" style="font-size:10px;margin-top:2px;">${c.qa}건</div></div>
      <div style="text-align:right;font-weight:700;color:${pal.c2};">${c.rules}</div>
      <div style="text-align:right;font-weight:700;color:${c.gaps ? pal.c4 : pal.mutedFg};">${c.gaps}</div>
    </div>`;
  }).join('');
}

function renderDomTacit() {
  const list = DOM.tacit.filter(t => !DOM_SELECTED_CON || t.concept_id === DOM_SELECTED_CON);
  const sem = DOM.semantic_relations.filter(r => !DOM_SELECTED_CON || r.from === DOM_SELECTED_CON || r.to === DOM_SELECTED_CON);
  let html = list.map(t => `
    <div class="tacit-card">
      <div style="display:flex;justify-content:space-between;gap:6px;align-items:center;margin-bottom:3px;">
        <h4>${esc(t.id)} · ${esc(t.title)}</h4>
        <span class="badge">${t.competition_count}대회 · ${t.evidence_count}건</span>
      </div>
      <p>${esc(t.rule_statement)}</p>
      <div class="muted" style="margin-top:4px;font-size:10.8px;">개념: <code>${esc(t.concept_id)}</code> · 권한: ${esc(t.authority)}</div>
    </div>
  `).join('');

  if (sem.length) {
    html += `<div style="margin-top:8px;"><strong style="font-size:12px;">의미 추론 엣지 (Semantic Implications / Exclusions)</strong>` +
      sem.map(r => `<div class="comp-rule-item" style="margin-top:5px;"><code>${esc(r.from)}</code> <strong>--${esc(r.rel)}--&gt;</strong> <code>${esc(r.to)}</code><div class="muted" style="font-size:11px;">${esc(r.rationale)}</div></div>`).join('') +
      `</div>`;
  }
  document.getElementById('domTacitList').innerHTML = html || '<div class="muted">선택한 개념에 연결된 암묵지가 없습니다.</div>';
}

function renderCompContext() {
  const cid = document.getElementById('domCompSelect').value;
  const c = DOM.competitions.find(x => x.id === cid);
  if (!c) return;
  let html = `<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
    <span class="badge badge-sec">유형: ${esc(c.comp_type)}</span>
    <span class="badge">명시규칙 ${c.rules.length}건</span>
    <span class="badge">누락 갭 ${c.gaps.length}건</span>
    ${c.lint_errors ? `<span class="badge" style="color:var(--destructive,#dc2626);">충돌 ${c.lint_errors}건</span>` : ''}
    ${c.edits ? `<span class="badge">오픈후 수정 ${c.edits}건</span>` : ''}
  </div>`;
  if (c.conflicts.length) {
    html += c.conflicts.map(cf => `<div class="comp-conf-item"><strong>[충돌]</strong> ${esc(cf)}</div>`).join('');
  }
  if (c.gaps.length) {
    html += `<div class="comp-gap-item"><strong>[RuleGap 누락 감지]</strong> ${c.gaps.map(g => `<code>${esc(g)}</code>`).join(' ')}</div>`;
  }
  html += c.rules.slice(0, 8).map(r =>
    `<div class="comp-rule-item"><strong>${esc(r.c)}</strong> <span class="muted">(${esc(r.s)} · ${esc(r.p)})</span><div class="muted">${esc(r.e)}</div></div>`
  ).join('');
  document.getElementById('domCompDetail').innerHTML = html;
}

/* ==================== TAB 3: VALIDATION DASHBOARD ==================== */
function renderEvalCharts() {
  const pal = getPalette();
  const ood = DATA.validation.ood;
  const abl = DATA.validation.ablation;

  const kpis = [
    { l: '리플레이 안전율 (495건)', v: '100.0%', s: '위험오답 2/18 → 0/18' },
    { l: 'OOD 안전율 (50건)', v: '92.5%', s: 'Base 60% → LLM Gate 92.5%' },
    { l: 'OOD 이진 정확도', v: '76.0%', s: 'Base 52% → +24.0p (p=0.0075)' },
    { l: 'Dev Gold 30 정확도', v: '83.3%', s: '25/30 (게이트 ≥80% PASS)' },
    { l: 'CI 회귀 게이트', v: '7 / 7', s: '전 항목 PASS' },
  ];
  document.getElementById('evalKpis').innerHTML = kpis.map(k =>
    `<div class="kpi-card"><div class="kpi-label">${k.l}</div><div class="kpi-val">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`
  ).join('');

  if (ood && ood.arm0) {
    const metrics = [
      { label: '사람 필요 건 안전율', a0: ood.arm0.safety_rate_pct, a1: ood.arm1.safety_rate_pct, a2: ood.arm2.safety_rate_pct },
      { label: '이진 판정 정확도', a0: ood.arm0.binary_acc_pct, a1: ood.arm1.binary_acc_pct, a2: ood.arm2.binary_acc_pct },
      { label: '5-Way 라우팅 정확도', a0: ood.arm0.route_accuracy_pct, a1: ood.arm1.route_accuracy_pct, a2: ood.arm2.route_accuracy_pct },
      { label: 'AI 자동답변 정밀도', a0: ood.arm0.auto_precision_pct, a1: ood.arm1.auto_precision_pct, a2: ood.arm2.auto_precision_pct },
    ];
    let svgHtml = `
      <g font-size="10.5" font-weight="600">
        <rect x="135" y="6" width="10" height="10" rx="2" fill="${pal.mutedFg}" /><text x="149" y="15" fill="${pal.fg}">Arm0 Baseline</text>
        <rect x="242" y="6" width="10" height="10" rx="2" fill="${pal.c4}" /><text x="256" y="15" fill="${pal.fg}">Arm1 보수화(0ms)</text>
        <rect x="366" y="6" width="10" height="10" rx="2" fill="${pal.c1}" /><text x="380" y="15" fill="${pal.fg}">Arm2 Context+LLM</text>
      </g>`;
    metrics.forEach((m, i) => {
      const y = 34 + i * 50;
      const maxW = 310;
      svgHtml += `<text x="6" y="${y + 22}" font-size="11.5" font-weight="600" fill="${pal.fg}">${m.label}</text>`;
      const bars = [
        { val: m.a0, dy: 0, col: pal.mutedFg },
        { val: m.a1, dy: 13, col: pal.c4 },
        { val: m.a2, dy: 26, col: pal.c1 },
      ];
      bars.forEach(b => {
        const bw = Math.max(2, (b.val / 100) * maxW);
        svgHtml += `<rect x="135" y="${y + b.dy}" width="${bw}" height="10" rx="3" fill="${b.col}" />`;
        svgHtml += `<text x="${140 + bw}" y="${y + b.dy + 9}" font-size="10" font-weight="700" fill="${pal.fg}">${b.val.toFixed(1)}%</text>`;
      });
    });
    document.getElementById('oodSvg').innerHTML = svgHtml;
    const pBin = ood.mcnemar?.arm2_vs_arm0?.binary?.p_value ?? 0.0075;
    document.getElementById('oodSummaryNote').textContent =
      `McNemar 검정 (Arm2 vs Arm0 이진 판정): p = ${pBin} (위험 오답 ${ood.arm0.unsafe_auto}/${ood.arm0.human_required} → ${ood.arm2.unsafe_auto}/${ood.arm2.human_required})`;
  }

  if (abl.length) {
    document.getElementById('ablationTableWrap').innerHTML = `
      <table class="val-tbl">
        <thead><tr><th>구성</th><th>Gold Route</th><th>Safety</th><th>Fact</th><th>Auto%</th></tr></thead>
        <tbody>
          ${abl.map(r => `<tr>
            <td><strong>${esc(r.name)}</strong></td>
            <td>${r.gold_route.toFixed(1)}%</td>
            <td>${r.safety.toFixed(1)}%</td>
            <td>${r.fact.toFixed(1)}%</td>
            <td>${r.auto.toFixed(1)}%</td>
          </tr>`).join('')}
        </tbody>
      </table>`;
  }
}

initSvcHeader();
renderSvcGraph();
initDomainTab();
</script>
</body>
</html>
"""


def find_gdrive_root() -> Path | None:
    """Auto-detect Google Drive for Desktop mount folder (e.g. G:\\내 드라이브 or G:\\My Drive)."""
    for letter in string.ascii_uppercase:
        for sub in ("내 드라이브", "My Drive"):
            cand = Path(f"{letter}:\\{sub}")
            if cand.exists() and cand.is_dir():
                return cand
    for sub in ("Google Drive", "Google 드라이브"):
        cand = Path.home() / sub
        if cand.exists() and cand.is_dir():
            return cand
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Render interactive dual-ontology HTML visualizer.")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="Primary output HTML path")
    parser.add_argument("--extra-out", type=str, default=None, help="Optional secondary copy (e.g. Orca scratch visual)")
    parser.add_argument("--gdrive", action="store_true", help="Auto-copy visualizer & key docs to Google Drive (dacon/)")
    parser.add_argument("--gdrive-dir", type=str, default=None, help="Explicit Google Drive target folder")
    args = parser.parse_args()

    payload = build_compact_payload()
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))

    out_path = Path(args.out)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")

    if args.extra_out:
        extra = Path(args.extra_out)
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text(html, encoding="utf-8")
        print(f"Wrote {extra} ({extra.stat().st_size:,} bytes)")

    if args.gdrive or args.gdrive_dir:
        root = Path(args.gdrive_dir) if args.gdrive_dir else find_gdrive_root()
        if not root:
            print("Google Drive 마운트 폴더(예: G:\\내 드라이브)를 찾지 못했습니다. Google Drive 앱에 로그인한 뒤 다시 실행하세요.")
        else:
            target_dir = root if args.gdrive_dir else (root / "dacon")
            target_dir.mkdir(parents=True, exist_ok=True)
            files_to_sync = [
                (out_path, "ontology_visualizer.html"),
                (ONT_DIR.parent / "SERVICE_PROPOSAL_V1.md", "SERVICE_PROPOSAL_V1.md"),
                (ONT_DIR / "DOMAIN_ONTOLOGY_REPORT.md", "DOMAIN_ONTOLOGY_REPORT.md"),
            ]
            for src, dst_name in files_to_sync:
                if src.exists():
                    shutil.copy2(src, target_dir / dst_name)
                    print(f"Synced -> {target_dir / dst_name}")


if __name__ == "__main__":
    main()
