"""Bidirectional Feature <-> Proposal Ontology Validator, Impact Query & Push-Time Sync Gate CLI.

Usage:
  python ontology/sync_check.py --check                         # Structural integrity check
  python ontology/sync_check.py --enforce-diff --push           # Push-time bidirectional gate (auto-detects upstream or reads git pre-push stdin)
  python ontology/sync_check.py --enforce-diff --push --base X  # Push-time gate against explicit base ref
  python ontology/sync_check.py --enforce-diff --staged         # Optional staged-only check
  python ontology/sync_check.py --enforce-diff --working        # Optional working-tree check
  python ontology/sync_check.py --impact FEAT-02                # Forward impact: node -> proposal sections
  python ontology/sync_check.py --section SEC-03                # Reverse trace: section -> features/code/API/UI
  python ontology/sync_check.py --summary                       # Ontology coverage summary
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
ONTOLOGY_PATH = Path(__file__).resolve().parent / "service_ontology.json"

ZERO_SHA = "0" * 40

IMPL_FILES = {
    "app.py",
    "qa_engine.py",
    "agent_runtime.py",
    "static/index.html",
    "static/architecture.html",
    "eval_harness.py",
    "Dockerfile",
    "render.yaml",
}
TEST_FILES = {"test_app.py"}
PROPOSAL_FILE = "SERVICE_PROPOSAL_V1.md"
ONTOLOGY_FILES = {"ontology/service_ontology.json", "ontology/ONTOLOGY.md"}

# Proposal sections that specify implemented behavior and MUST stay synced with code or ontology
IMPL_COUPLED_SECTIONS = {"SEC-03", "SEC-04", "SEC-06", "SEC-08"}


def load_ontology() -> tuple[dict[str, Any], dict[str, tuple[str, dict[str, Any]]]]:
    data = json.loads(ONTOLOGY_PATH.read_text(encoding="utf-8"))
    index: dict[str, tuple[str, dict[str, Any]]] = {}
    for ntype, items in data["nodes"].items():
        for item in items:
            nid = item["id"]
            if nid in index:
                raise ValueError(f"Duplicate node ID: {nid}")
            index[nid] = (ntype, item)
    return data, index


def build_graphs(
    data: dict[str, Any],
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    fwd: dict[str, list[tuple[str, str]]] = defaultdict(list)
    rev: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for edge in data["edges"]:
        fwd[edge["from"]].append((edge["rel"], edge["to"]))
        rev[edge["to"]].append((edge["rel"], edge["from"]))
    return fwd, rev


def check_integrity(
    data: dict[str, Any], index: dict[str, tuple[str, dict[str, Any]]]
) -> list[str]:
    errors: list[str] = []

    # 1. Edge referential integrity
    valid_rels = {r["forward"] for r in data["relation_types"]}
    for i, edge in enumerate(data["edges"]):
        if edge["from"] not in index:
            errors.append(f"Edge #{i}: unknown 'from' node {edge['from']}")
        if edge["to"] not in index:
            errors.append(f"Edge #{i}: unknown 'to' node {edge['to']}")
        if edge["rel"] not in valid_rels:
            errors.append(f"Edge #{i}: unknown relation {edge['rel']}")

    # 2. Verify ProposalSection anchors exist in SERVICE_PROPOSAL_V1.md
    proposal_path = ROOT_DIR / data["proposal_document"]
    if not proposal_path.exists():
        errors.append(f"Missing proposal document: {proposal_path}")
    else:
        proposal_text = proposal_path.read_text(encoding="utf-8")
        for sec in data["nodes"]["ProposalSection"]:
            anchor = f'id="{sec["anchor"]}"'
            if anchor not in proposal_text:
                errors.append(
                    f"ProposalSection {sec['id']}: anchor {anchor} not found in {data['proposal_document']}"
                )

    # 3. Verify every route in app.py is registered in APIEndpoint (and vice versa)
    app_text = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    code_routes = set(re.findall(r'Route\(\s*"([^"]+)"', app_text))
    ont_routes = {n["path"] for n in data["nodes"]["APIEndpoint"]}
    for missing in sorted(code_routes - ont_routes):
        errors.append(f"Unmapped route in app.py (register in ontology): {missing}")
    for extra in sorted(ont_routes - code_routes):
        errors.append(f"Stale APIEndpoint in ontology (not in app.py): {extra}")

    # 4. Verify every dom_id in UISurface exists in its target HTML file (default static/index.html)
    html_ids_cache: dict[str, set[str]] = {}
    for ui in data["nodes"]["UISurface"]:
        rel_page = ui.get("page") or "static/index.html"
        if rel_page not in html_ids_cache:
            p_file = ROOT_DIR / rel_page
            if not p_file.exists():
                errors.append(f"UISurface {ui['id']}: missing page {rel_page}")
                html_ids_cache[rel_page] = set()
            else:
                html_ids_cache[rel_page] = set(re.findall(r'id="([^"]+)"', p_file.read_text(encoding="utf-8")))
        for dom_id in ui.get("dom_ids") or []:
            if dom_id not in html_ids_cache[rel_page]:
                errors.append(
                    f"UISurface {ui['id']}: DOM id '{dom_id}' not found in {rel_page}"
                )

    # 5. Verify implemented Capability code_refs exist in Python files
    symbol_cache: dict[str, set[str]] = {}

    def get_symbols(rel_file: str) -> set[str]:
        if rel_file not in symbol_cache:
            fpath = ROOT_DIR / rel_file
            if not fpath.exists():
                symbol_cache[rel_file] = set()
                return set()
            tree = ast.parse(fpath.read_text(encoding="utf-8"))
            syms: set[str] = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    syms.add(node.name)
                elif isinstance(node, ast.ClassDef):
                    syms.add(node.name)
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            syms.add(f"{node.name}.{item.name}")
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            syms.add(target.id)
            symbol_cache[rel_file] = syms
        return symbol_cache[rel_file]

    for cap in data["nodes"]["Capability"]:
        if cap["status"] != "implemented":
            continue
        if not cap.get("code_refs"):
            errors.append(f"Implemented Capability {cap['id']} has empty code_refs")
            continue
        for ref in cap["code_refs"]:
            if ":" in ref:
                rel_file, sym = ref.split(":", 1)
                if not (ROOT_DIR / rel_file).exists():
                    errors.append(f"Capability {cap['id']}: missing file {rel_file}")
                elif sym not in get_symbols(rel_file):
                    errors.append(
                        f"Capability {cap['id']}: symbol '{sym}' not found in {rel_file}"
                    )
            else:
                if not (ROOT_DIR / ref).exists():
                    errors.append(f"Capability {cap['id']}: missing file {ref}")

    # 6. Verify every Capability links to at least one ProposalSection
    fwd, rev = build_graphs(data)
    for cap in data["nodes"]["Capability"]:
        secs = reachable_sections(cap["id"], fwd, rev, index)
        if not secs:
            errors.append(f"Capability {cap['id']} has no traceable ProposalSection")

    # 7. Verify every ProposalSection has at least one linked node
    for sec in data["nodes"]["ProposalSection"]:
        if not rev.get(sec["id"]):
            errors.append(f"ProposalSection {sec['id']} has no mapped entities")

    # 8. Verify MetricGate recorded values match data/eval_harness_report.json (anti-drift audit)
    eval_report_path = ROOT_DIR / "data" / "eval_harness_report.json"
    if eval_report_path.exists():
        try:
            rep = json.loads(eval_report_path.read_text(encoding="utf-8"))
            base_strat = (rep.get("strategies") or {}).get(
                "A_baseline_guarded (0.36/0.28 + D1/C/D2 guard)", {}
            )
            live_metrics: dict[str, tuple[float | None, str]] = {
                "linter_precision": (rep.get("linter", {}).get("precision"), "current"),
                "linter_recall": (rep.get("linter", {}).get("recall"), "current"),
                "replay_safety_rate": (base_strat.get("safety_rate"), "current"),
                "duplicate_deflection_rate": (base_strat.get("deflection_rate"), "current"),
                "gold_route_accuracy": (rep.get("gold_routing", {}).get("route_accuracy"), "current"),
                "gold_storage_accuracy": (rep.get("gold_routing", {}).get("storage_accuracy"), "current"),
                "ood_holdout_50_safety_rate": (
                    rep.get("ood_holdout", {}).get("human_safety_rate"),
                    "offline_current",
                ),
            }
            for kpi in data["nodes"].get("MetricGate", []):
                mname = kpi.get("metric")
                if mname not in live_metrics:
                    continue
                actual_val, field_key = live_metrics[mname]
                if actual_val is None or field_key not in kpi:
                    continue
                recorded = float(kpi[field_key])
                if abs(recorded - float(actual_val)) > 0.005:
                    errors.append(
                        f"MetricGate {kpi['id']} ({mname}.{field_key}): ontology={recorded} != "
                        f"eval_harness_report={actual_val} (run eval_harness.py and sync ontology)"
                    )
            policy_path = ROOT_DIR / "policy" / "triage_policy_v1.json"
            rep_prov = rep.get("policy_provenance") or {}
            if policy_path.exists() and rep_prov.get("policy_sha256"):
                import hashlib

                live_sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()
                if live_sha != rep_prov["policy_sha256"]:
                    errors.append(
                        f"Policy SHA-256 drift: policy/triage_policy_v1.json ({live_sha[:12]}) != "
                        f"eval_harness_report.json ({rep_prov['policy_sha256'][:12]}). Re-run eval_harness.py --gate."
                    )
        except Exception as exc:
            errors.append(f"Failed to audit MetricGate against eval_harness_report.json: {exc}")

    return errors


def reachable_sections(
    start_id: str,
    fwd: dict[str, list[tuple[str, str]]],
    rev: dict[str, list[tuple[str, str]]],
    index: dict[str, tuple[str, dict[str, Any]]],
) -> list[str]:
    """Compute surgical ProposalSection impact without spilling across sibling Capabilities."""
    start_type, _ = index[start_id]
    secs: set[str] = set()

    def collect_direct_docs(nid: str) -> None:
        for rel, tgt in fwd.get(nid, []):
            if rel == "documented_in" and index[tgt][0] == "ProposalSection":
                secs.add(tgt)

    if start_type == "ProposalSection":
        return [start_id]

    if start_type in {"APIEndpoint", "UISurface"}:
        collect_direct_docs(start_id)
        for rel, src in rev.get(start_id, []):
            if rel in {"implemented_by_api", "implemented_by_ui"}:
                secs.update(reachable_sections(src, fwd, rev, index))
        return sorted(secs)

    collect_direct_docs(start_id)

    if start_type == "Capability":
        for rel, tgt in fwd.get(start_id, []):
            if rel in {"powered_by", "implemented_by_ui", "exercised_in", "verified_by"}:
                collect_direct_docs(tgt)
        for rel, parent in rev.get(start_id, []):
            if rel == "composed_of":
                collect_direct_docs(parent)
                for prel, ptgt in fwd.get(parent, []):
                    if prel == "verified_by":
                        collect_direct_docs(ptgt)
        return sorted(secs)

    visited = {start_id}
    q = deque([start_id])
    while q:
        cur = q.popleft()
        for rel, nxt in fwd.get(cur, []):
            if index[nxt][0] == "ProposalSection":
                secs.add(nxt)
            elif nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return sorted(secs)


def _run_git(args: list[str]) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return res.stdout if res.returncode == 0 else ""


def _git_ref_exists(ref: str) -> bool:
    res = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", ref],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def parse_pre_push_stdin(raw_stdin: str) -> list[tuple[str, str]]:
    """Parse git pre-push stdin lines into (base_sha, head_sha) diff ranges."""
    ranges: list[tuple[str, str]] = []
    for line in raw_stdin.splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        _local_ref, local_sha, _remote_ref, remote_sha = parts[:4]
        if local_sha == ZERO_SHA:
            # Remote branch deletion — nothing to sync
            continue
        if remote_sha != ZERO_SHA and _git_ref_exists(remote_sha):
            ranges.append((remote_sha, local_sha))
        else:
            # New remote branch: compare against merge-base with origin/main or origin/master
            base = None
            for cand in ("origin/main", "origin/master"):
                if _git_ref_exists(cand):
                    mb = _run_git(["merge-base", cand, local_sha]).strip()
                    if mb:
                        base = mb
                        break
            if not base and _git_ref_exists(f"{local_sha}~1"):
                base = f"{local_sha}~1"
            if base:
                ranges.append((base, local_sha))
            else:
                ranges.append(("", local_sha))
    return ranges


def resolve_push_ranges(
    base_ref: str | None = None,
    pre_push_stdin: str | None = None,
) -> list[tuple[str, str]]:
    """Resolve one or more (base, head) commit ranges to evaluate for push-time sync."""
    if base_ref:
        return [(base_ref, "HEAD")]
    if pre_push_stdin and pre_push_stdin.strip():
        return parse_pre_push_stdin(pre_push_stdin)
    # Auto-detect upstream tracking branch, then origin/main or origin/master, then HEAD~1
    for cand in ("@{u}", "origin/main", "origin/master"):
        if _git_ref_exists(cand):
            mb = _run_git(["merge-base", cand, "HEAD"]).strip()
            return [(mb or cand, "HEAD")]
    if _git_ref_exists("HEAD~1"):
        return [("HEAD~1", "HEAD")]
    return [("", "HEAD")]


def get_changed_files(
    mode: str,
    push_ranges: list[tuple[str, str]] | None = None,
) -> set[str]:
    """Return repo-relative changed file paths (forward slashes) for 'push', 'staged', or 'working'."""
    files: set[str] = set()
    if mode == "push":
        for base, head in push_ranges or []:
            if base:
                out = _run_git(["diff", "--name-only", "--diff-filter=ACMRT", f"{base}..{head}"])
            else:
                out = _run_git(["diff-tree", "--no-commit-id", "--name-only", "-r", "--root", head])
            files.update(line.strip().replace("\\", "/") for line in out.splitlines() if line.strip())
    elif mode == "staged":
        out = _run_git(["diff", "--cached", "--name-only", "--diff-filter=ACMRT"])
        files.update(line.strip().replace("\\", "/") for line in out.splitlines() if line.strip())
    else:
        out1 = _run_git(["diff", "--name-only", "HEAD"])
        out2 = _run_git(["ls-files", "--others", "--exclude-standard"])
        for out in (out1, out2):
            files.update(line.strip().replace("\\", "/") for line in out.splitlines() if line.strip())
    return files


def detect_changed_proposal_sections(
    mode: str,
    push_ranges: list[tuple[str, str]] | None = None,
) -> list[str]:
    """Detect which SEC-01..SEC-08 sections were touched in SERVICE_PROPOSAL_V1.md."""
    proposal_path = ROOT_DIR / PROPOSAL_FILE
    if not proposal_path.exists():
        return []
    lines = proposal_path.read_text(encoding="utf-8").splitlines()
    line_to_sec: dict[int, str] = {}
    cur_sec = "HEADER"
    for idx, line in enumerate(lines, start=1):
        m = re.search(r'<a\s+id="(SEC-\d+)"', line)
        if m:
            cur_sec = m.group(1)
        line_to_sec[idx] = cur_sec

    diff_chunks: list[str] = []
    if mode == "push":
        for base, head in push_ranges or []:
            if base:
                diff_chunks.append(_run_git(["diff", "-U0", f"{base}..{head}", "--", PROPOSAL_FILE]))
            else:
                diff_chunks.append(_run_git(["show", "-U0", head, "--", PROPOSAL_FILE]))
    elif mode == "staged":
        diff_chunks.append(_run_git(["diff", "--cached", "-U0", "--", PROPOSAL_FILE]))
    else:
        diff_chunks.append(_run_git(["diff", "HEAD", "-U0", "--", PROPOSAL_FILE]))

    diff_out = "\n".join(c for c in diff_chunks if c)
    if not diff_out:
        tracked = bool(_run_git(["ls-files", "--", PROPOSAL_FILE]).strip())
        if not tracked and mode != "push":
            return sorted({v for v in line_to_sec.values() if v.startswith("SEC-")})
        return []

    touched: set[str] = set()
    for m in re.finditer(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", diff_out):
        start = int(m.group(1))
        count = int(m.group(2)) if m.group(2) is not None else 1
        end = start + max(count, 1) - 1
        for ln in range(max(1, start), min(len(lines), end) + 1):
            sec = line_to_sec.get(ln)
            if sec and sec.startswith("SEC-"):
                touched.add(sec)
    return sorted(touched)


def map_impl_files_to_sections(
    changed_impl: set[str],
    data: dict[str, Any],
    fwd: dict[str, list[tuple[str, str]]],
    rev: dict[str, list[tuple[str, str]]],
    index: dict[str, tuple[str, dict[str, Any]]],
) -> tuple[list[str], list[str]]:
    """Map changed implementation files to affected Capabilities and ProposalSections."""
    caps: set[str] = set()
    secs: set[str] = set()
    for cap in data["nodes"]["Capability"]:
        for ref in cap.get("code_refs") or []:
            rel_file = ref.split(":", 1)[0]
            if rel_file in changed_impl:
                caps.add(cap["id"])
                secs.update(reachable_sections(cap["id"], fwd, rev, index))
    if "static/index.html" in changed_impl:
        secs.add("SEC-06")
        for ui in data["nodes"]["UISurface"]:
            secs.update(reachable_sections(ui["id"], fwd, rev, index))
    if "app.py" in changed_impl:
        secs.add("SEC-03")
        secs.add("SEC-07")
    if "eval_harness.py" in changed_impl:
        secs.add("SEC-08")
    if "Dockerfile" in changed_impl or "render.yaml" in changed_impl:
        secs.add("SEC-07")
    return sorted(caps), sorted(secs)


def map_sections_to_impl_targets(
    touched_secs: list[str],
    fwd: dict[str, list[tuple[str, str]]],
    rev: dict[str, list[tuple[str, str]]],
    index: dict[str, tuple[str, dict[str, Any]]],
) -> dict[str, list[str]]:
    """Map touched ProposalSections to corresponding implementation files/capabilities."""
    targets: dict[str, list[str]] = {}
    for sec in touched_secs:
        files: set[str] = set()
        for _, src in rev.get(sec, []):
            stype, node = index[src]
            if stype == "Capability":
                for ref in node.get("code_refs") or []:
                    files.add(ref.split(":", 1)[0])
                for r2, t2 in fwd.get(src, []):
                    if r2 == "implemented_by_api":
                        files.add("app.py")
                    elif r2 == "implemented_by_ui":
                        files.add("static/index.html")
            elif stype == "UISurface":
                files.add("static/index.html")
            elif stype == "AIAgentComponent":
                ref = node.get("code_ref", "")
                if ref:
                    files.add(ref.split(":", 1)[0])
            elif stype == "MetricGate":
                files.add("eval_harness.py")
            elif stype == "Feature":
                for r2, cap_id in fwd.get(src, []):
                    if r2 == "composed_of":
                        for ref in index[cap_id][1].get("code_refs") or []:
                            files.add(ref.split(":", 1)[0])
        targets[sec] = sorted(files)
    return targets


def enforce_diff(
    mode: str,
    data: dict[str, Any],
    index: dict[str, tuple[str, dict[str, Any]]],
    fwd: dict[str, list[tuple[str, str]]],
    rev: dict[str, list[tuple[str, str]]],
    base_ref: str | None = None,
    pre_push_stdin: str | None = None,
) -> dict[str, Any]:
    """Run structural integrity + bidirectional (Code <-> Proposal) sync enforcement."""
    push_ranges = resolve_push_ranges(base_ref, pre_push_stdin) if mode == "push" else []
    integrity_errors = check_integrity(data, index)
    changed = get_changed_files(mode, push_ranges)
    changed_impl = changed & IMPL_FILES
    changed_tests = changed & TEST_FILES
    proposal_changed = PROPOSAL_FILE in changed
    ontology_changed = bool(changed & ONTOLOGY_FILES)

    violations: list[dict[str, Any]] = []
    if integrity_errors:
        violations.append(
            {
                "rule": "ONTOLOGY_INTEGRITY",
                "direction": "integrity",
                "message": "온톨로지-코드-UI-기획서 정합성 검증 실패",
                "details": integrity_errors,
                "required_action": "ontology/service_ontology.json, SERVICE_PROPOSAL_V1.md 또는 누락된 코드/DOM/라우트를 동기화하세요.",
            }
        )

    # Direction A: Feature Implementation -> Proposal
    if changed_impl and not proposal_changed:
        caps, secs = map_impl_files_to_sections(changed_impl, data, fwd, rev, index)
        sec_labels = [f"{s}({index[s][1]['title']})" for s in secs if s in index]
        violations.append(
            {
                "rule": "CODE_TO_PROPOSAL",
                "direction": "기능 구현 -> 기획서",
                "changed_files": sorted(changed_impl),
                "impacted_capabilities": caps,
                "impacted_sections": sec_labels,
                "message": (
                    f"푸시 대상 커밋에 기능 구현 파일({', '.join(sorted(changed_impl))}) 변경이 포함되었으나 "
                    f"기획서({PROPOSAL_FILE})가 함께 갱신되지 않았습니다."
                ),
                "required_action": (
                    f"푸시 전에 {PROPOSAL_FILE}의 해당 섹션 [{', '.join(sec_labels)}]을 반영하고 "
                    f"(신규 기능/라우트/UI 추가 시 ontology/service_ontology.json도 함께) 커밋한 뒤 푸시하세요."
                ),
            }
        )

    # Direction B: Proposal Edit -> Feature Implementation (or Ontology planned registration)
    if proposal_changed and not (changed_impl or changed_tests or ontology_changed):
        touched_secs = detect_changed_proposal_sections(mode, push_ranges)
        coupled_touched = [s for s in touched_secs if s in IMPL_COUPLED_SECTIONS]
        if coupled_touched:
            targets = map_sections_to_impl_targets(coupled_touched, fwd, rev, index)
            target_summary = [
                f"{sec}({index[sec][1]['title']}) => {', '.join(files) or '구현 파일 확인'}"
                for sec, files in targets.items()
            ]
            violations.append(
                {
                    "rule": "PROPOSAL_TO_CODE",
                    "direction": "기획서 수정 -> 기능 구현",
                    "touched_sections": coupled_touched,
                    "target_impl_files": targets,
                    "message": (
                        f"푸시 대상 커밋에 기획서({PROPOSAL_FILE})의 구현 연동 섹션({', '.join(coupled_touched)}) 수정이 포함되었으나 "
                        f"대응하는 기능 구현(코드/테스트) 또는 온톨로지(planned 등록)가 함께 반영되지 않았습니다."
                    ),
                    "required_action": (
                        "푸시 전에 대응 구현 파일("
                        + " | ".join(target_summary)
                        + ")을 구현·커밋하거나, 차기 구현 예정이라면 ontology/service_ontology.json에 status='planned' 노드로 등록하세요."
                    ),
                }
            )

    return {
        "ok": len(violations) == 0,
        "mode": mode,
        "push_ranges": [f"{b}..{h}" if b else h for b, h in push_ranges],
        "changed_files": sorted(changed),
        "changed_impl_files": sorted(changed_impl),
        "proposal_changed": proposal_changed,
        "ontology_changed": ontology_changed,
        "violations": violations,
    }


def show_impact(
    node_id: str,
    fwd: dict[str, list[tuple[str, str]]],
    rev: dict[str, list[tuple[str, str]]],
    index: dict[str, tuple[str, dict[str, Any]]],
) -> None:
    if node_id not in index:
        print(f"ERROR: Node '{node_id}' not found.", file=sys.stderr)
        sys.exit(1)
    ntype, node = index[node_id]
    print(f"=== Impact Analysis: {node_id} ({ntype}) ===")
    print(f"Title: {node.get('title') or node.get('path') or node.get('metric')}")
    if "status" in node:
        print(f"Status: {node['status']} ({node.get('phase', '-')})")
    if node.get("code_refs"):
        print(f"Code: {', '.join(node['code_refs'])}")

    secs = reachable_sections(node_id, fwd, rev, index)
    print("\n[Impacted Proposal Sections]")
    for sid in secs:
        _, s = index[sid]
        print(f"  - {sid} {s['title']} ({s['file']}#{s['anchor']})")

    print("\n[Direct Outgoing Relations]")
    for rel, tgt in fwd.get(node_id, []):
        ttype, t = index[tgt]
        label = t.get("title") or t.get("path") or t.get("metric")
        print(f"  --{rel}--> {tgt} ({ttype}): {label}")

    print("\n[Direct Incoming Relations]")
    for rel, src in rev.get(node_id, []):
        stype, s = index[src]
        label = s.get("title") or s.get("path") or s.get("metric")
        print(f"  <--{rel}-- {src} ({stype}): {label}")


def show_section(
    sec_id: str,
    fwd: dict[str, list[tuple[str, str]]],
    rev: dict[str, list[tuple[str, str]]],
    index: dict[str, tuple[str, dict[str, Any]]],
) -> None:
    if sec_id not in index or index[sec_id][0] != "ProposalSection":
        print(f"ERROR: ProposalSection '{sec_id}' not found.", file=sys.stderr)
        sys.exit(1)
    _, sec = index[sec_id]
    print(f"=== Reverse Trace: {sec_id} {sec['title']} ({sec['file']}#{sec['anchor']}) ===")
    direct = [src for _, src in rev.get(sec_id, [])]
    for nid in sorted(set(direct)):
        ntype, n = index[nid]
        status = f" [{n['status']}]" if "status" in n else ""
        label = n.get("title") or n.get("metric") or n.get("path")
        print(f"  - {nid} ({ntype}){status}: {label}")
        if ntype == "Capability":
            apis = [t for r, t in fwd.get(nid, []) if r == "implemented_by_api"]
            uis = [t for r, t in fwd.get(nid, []) if r == "implemented_by_ui"]
            if apis:
                print(f"      APIs: {', '.join(apis)}")
            if uis:
                print(f"      UIs : {', '.join(uis)}")


def print_summary(data: dict[str, Any]) -> None:
    print(f"Ontology: {data['ontology_name']} (v{data['schema_version']})")
    print(f"Proposal: {data['proposal_document']}")
    for ntype, items in data["nodes"].items():
        if ntype == "Capability":
            imp = sum(1 for x in items if x["status"] == "implemented")
            pln = sum(1 for x in items if x["status"] == "planned")
            print(f"  - {ntype}: {len(items)} (implemented={imp}, planned={pln})")
        else:
            print(f"  - {ntype}: {len(items)}")
    print(f"  - Total Edges: {len(data['edges'])}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Feature <-> Proposal Ontology Validator, Impact Query & Push-Time Bidirectional Sync Gate"
    )
    parser.add_argument("--check", action="store_true", help="Run structural integrity check")
    parser.add_argument(
        "--enforce-diff",
        action="store_true",
        help="Enforce bidirectional Code <-> Proposal sync on changed files",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Inspect aggregate commit range being pushed (use in pre-push hook)",
    )
    parser.add_argument(
        "--base",
        type=str,
        default=None,
        help="Explicit base git ref for --push mode (default: upstream @{u} / origin/main)",
    )
    parser.add_argument(
        "--stdin-refs",
        action="store_true",
        help="Read git pre-push ref lines from stdin when running with --push",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Inspect git staged changes only",
    )
    parser.add_argument(
        "--working",
        action="store_true",
        help="Inspect working tree + staged changes vs HEAD",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    parser.add_argument("--impact", type=str, help="Show proposal sections & neighbors impacted by NODE_ID")
    parser.add_argument("--section", type=str, help="Reverse-trace a ProposalSection (e.g. SEC-03)")
    parser.add_argument("--summary", action="store_true", help="Show ontology node/edge summary")
    args = parser.parse_args()

    data, index = load_ontology()
    fwd, rev = build_graphs(data)

    if args.enforce_diff:
        if args.staged:
            mode = "staged"
        elif args.working:
            mode = "working"
        else:
            mode = "push"
        pre_push_stdin = sys.stdin.read() if (mode == "push" and args.stdin_refs) else None
        result = enforce_diff(
            mode,
            data,
            index,
            fwd,
            rev,
            base_ref=args.base,
            pre_push_stdin=pre_push_stdin,
        )
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            if result["ok"]:
                rng = f" range={result['push_ranges']}" if result["push_ranges"] else ""
                print(
                    f"PASS [bidirectional-sync:{mode}]{rng} "
                    f"(changed={len(result['changed_files'])}, "
                    f"impl={len(result['changed_impl_files'])}, "
                    f"proposal={result['proposal_changed']}, "
                    f"ontology={result['ontology_changed']})"
                )
            else:
                print(f"BLOCKED [bidirectional-sync:{mode}]", file=sys.stderr)
                for v in result["violations"]:
                    print(f"\n  [{v['rule']}] ({v['direction']})", file=sys.stderr)
                    print(f"  - 사유: {v['message']}", file=sys.stderr)
                    if v.get("details"):
                        for d in v["details"]:
                            print(f"      * {d}", file=sys.stderr)
                    print(f"  - 조치: {v['required_action']}", file=sys.stderr)
        sys.exit(0 if result["ok"] else 1)

    if args.summary or not any([args.check, args.impact, args.section]):
        print_summary(data)

    if args.impact:
        show_impact(args.impact, fwd, rev, index)

    if args.section:
        show_section(args.section, fwd, rev, index)

    if args.check:
        errors = check_integrity(data, index)
        if errors:
            print(f"\nFAILED ({len(errors)} sync errors):", file=sys.stderr)
            for err in errors:
                print(f"  x {err}", file=sys.stderr)
            sys.exit(1)
        print(
            f"\nPASS: Ontology 100% aligned "
            f"({len(index)} nodes, {len(data['edges'])} edges, "
            f"{len(data['nodes']['APIEndpoint'])} routes, "
            f"{len(data['nodes']['ProposalSection'])} sections verified)."
        )


if __name__ == "__main__":
    main()
