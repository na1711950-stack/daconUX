"""Bidirectional Feature <-> Proposal Ontology Validator & Impact Query CLI.

Usage:
  python ontology/sync_check.py --check             # Verify code, UI, proposal & ontology alignment
  python ontology/sync_check.py --impact FEAT-02    # Show proposal sections & artifacts impacted by a node
  python ontology/sync_check.py --section SEC-03    # Reverse-trace a proposal section to features/code/API/UI
  python ontology/sync_check.py --summary           # Print ontology coverage summary
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
ONTOLOGY_PATH = Path(__file__).resolve().parent / "service_ontology.json"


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


def build_graphs(data: dict[str, Any]) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    fwd: dict[str, list[tuple[str, str]]] = defaultdict(list)
    rev: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for edge in data["edges"]:
        fwd[edge["from"]].append((edge["rel"], edge["to"]))
        rev[edge["to"]].append((edge["rel"], edge["from"]))
    return fwd, rev


def check_integrity(data: dict[str, Any], index: dict[str, tuple[str, dict[str, Any]]]) -> list[str]:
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
                errors.append(f"ProposalSection {sec['id']}: anchor {anchor} not found in {data['proposal_document']}")

    # 3. Verify every route in app.py is registered in APIEndpoint (and vice versa)
    app_text = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    code_routes = set(re.findall(r'Route\(\s*"([^"]+)"', app_text))
    ont_routes = {n["path"] for n in data["nodes"]["APIEndpoint"]}
    for missing in sorted(code_routes - ont_routes):
        errors.append(f"Unmapped route in app.py (add to ontology): {missing}")
    for extra in sorted(ont_routes - code_routes):
        errors.append(f"Stale APIEndpoint in ontology (not in app.py): {extra}")

    # 4. Verify every dom_id in UISurface exists in static/index.html
    html_text = (ROOT_DIR / "static" / "index.html").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([^"]+)"', html_text))
    for ui in data["nodes"]["UISurface"]:
        for dom_id in ui.get("dom_ids") or []:
            if dom_id not in html_ids:
                errors.append(f"UISurface {ui['id']}: DOM id '{dom_id}' not found in static/index.html")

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
                    errors.append(f"Capability {cap['id']}: symbol '{sym}' not found in {rel_file}")
            else:
                if not (ROOT_DIR / ref).exists():
                    errors.append(f"Capability {cap['id']}: missing file {ref}")

    # 6. Verify every Capability links to at least one ProposalSection (directly or via Feature/AI/UI/Scenario)
    fwd, rev = build_graphs(data)
    for cap in data["nodes"]["Capability"]:
        secs = reachable_sections(cap["id"], fwd, rev, index)
        if not secs:
            errors.append(f"Capability {cap['id']} has no traceable ProposalSection")

    # 7. Verify every ProposalSection has at least one linked node
    for sec in data["nodes"]["ProposalSection"]:
        if not rev.get(sec["id"]):
            errors.append(f"ProposalSection {sec['id']} has no mapped entities")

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
        # Map API/UI back to owning Capabilities first
        collect_direct_docs(start_id)
        for rel, src in rev.get(start_id, []):
            if rel in {"implemented_by_api", "implemented_by_ui"}:
                secs.update(reachable_sections(src, fwd, rev, index))
        return sorted(secs)

    collect_direct_docs(start_id)

    if start_type == "Capability":
        # Own AI, UI, Scenario, KPI -> their ProposalSections
        for rel, tgt in fwd.get(start_id, []):
            if rel in {"powered_by", "implemented_by_ui", "exercised_in", "verified_by"}:
                collect_direct_docs(tgt)
        # Parent Feature's direct sections & KPIs (do NOT expand into sibling Capabilities)
        for rel, parent in rev.get(start_id, []):
            if rel == "composed_of":
                collect_direct_docs(parent)
                for prel, ptgt in fwd.get(parent, []):
                    if prel == "verified_by":
                        collect_direct_docs(ptgt)
        return sorted(secs)

    # For Feature, Problem, AIAgentComponent, Scenario, MetricGate: bounded forward BFS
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
        # Show linked APIs/UIs for Capabilities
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
    parser = argparse.ArgumentParser(description="Feature <-> Proposal Ontology Validator & Query CLI")
    parser.add_argument("--check", action="store_true", help="Run full integrity & code/doc sync check")
    parser.add_argument("--impact", type=str, help="Show proposal sections & neighbors impacted by NODE_ID")
    parser.add_argument("--section", type=str, help="Reverse-trace a ProposalSection (e.g. SEC-03)")
    parser.add_argument("--summary", action="store_true", help="Show ontology node/edge summary")
    args = parser.parse_args()

    data, index = load_ontology()
    fwd, rev = build_graphs(data)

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
            f"{len(data['nodes']['APIEndpoint'])}/16 routes, "
            f"{len(data['nodes']['ProposalSection'])}/8 sections verified)."
        )


if __name__ == "__main__":
    main()
