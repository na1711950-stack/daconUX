"""Pluggable Guardrailed AI Agent runtime for Dacon/Daker Q&A & Announcement Auditing.

Supports:
1. Local Ollama HTTP server (auto-detected, default chat model e.g. llama3.1:latest)
2. Gemini / OpenAI / Anthropic via environment variables or runtime session config
3. Grounded deterministic synthesis fallback (zero network dependency, 100% safety)
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid

import httpx

from qa_engine import CompetitionHub, LOCKED_POLICY, informative_tokens, lint_announcement, make_evidence_id

OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
TRACE_LOG_PATH = Path(__file__).resolve().parent / "data" / "pipeline_traces.jsonl"
MAX_TRACES_IN_MEMORY = 1000
# Eligibility auto-answer promotion is OFF by default: on 18 real eligibility holds, llama3.1:8b promoted 4
# and 2 were wrong (quoted the right clause, inverted the conclusion). Enable only with a validated stronger model.
ELIGIBILITY_AUTO_ANSWER_DEFAULT = os.environ.get("ELIGIBILITY_AUTO_ANSWER", "0") == "1"
# 운영진이 직접 지정한 LLM 공급자 (auto/grounded 제외) — 연결 실패 시 Ollama 대체, 그마저 없으면 fail-closed
EXPLICIT_LLM_PROVIDERS = {"gemini", "openai", "anthropic", "ollama"}
PREFERRED_OLLAMA_ORDER = [
    "llama3.1:latest",
    "llama3.2:latest",
    "qwen2.5-coder:7b",
    "gemma4:26b-a4b-it-q4_K_M",
]

_FACT_STOPWORDS = {
    "안녕하세요", "데이콘입니다", "데이콘", "감사합니다", "참고", "부탁드립니다",
    "문의주신", "답변드립니다", "안내드립니다", "가능합니다", "경우", "관련", "사항",
    "대회", "진행", "제출", "기준", "대한", "아래", "내용", "확인", "해당",
}


def _extract_fact_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[가-힣a-zA-Z0-9]{2,}", (text or "").lower())
    return {t for t in tokens if t not in _FACT_STOPWORDS}


def _compute_factual_overlap(ai_text: str, staff_text: str) -> dict[str, Any] | None:
    if not (staff_text or "").strip():
        return None
    h_toks = _extract_fact_tokens(staff_text)
    if not h_toks:
        return {"score": 1.0, "matched_tokens": [], "missing_tokens": []}
    a_toks = _extract_fact_tokens(ai_text)
    matched = sorted(h_toks & a_toks, key=lambda x: (-len(x), x))
    missing = sorted(h_toks - a_toks, key=lambda x: (-len(x), x))
    return {
        "score": round(len(matched) / len(h_toks), 4),
        "matched_tokens": matched[:8],
        "missing_tokens": missing[:8],
    }


def _pick_default_ollama_model(models: list[str]) -> str | None:
    chat_models = [m for m in models if "bge-" not in m.lower() and "embed" not in m.lower()]
    if not chat_models:
        return None
    for pref in PREFERRED_OLLAMA_ORDER:
        if pref in chat_models:
            return pref
    return chat_models[0]


async def list_ollama_models() -> tuple[bool, list[str]]:
    """Probe local Ollama daemon for available chat models."""
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if resp.status_code != 200:
                return False, []
            names = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
            chat_names = [n for n in names if "bge-" not in n.lower() and "embed" not in n.lower()]
            return True, chat_names
    except Exception:
        return False, []


GEMINI_API_VERSION = "v1beta"  # 목록 조회와 생성 호출이 반드시 같은 버전을 사용
GEMINI_API_BASE = f"https://generativelanguage.googleapis.com/{GEMINI_API_VERSION}"
_GEMINI_EXCLUDE = (
    "tts", "image", "live", "audio", "embedding", "aqa", "vision", "robotics", "computer-use",
    "nano-banana", "omni", "transcribe", "customtools",
)
_gemini_models_cache: dict[str, tuple[float, list[str]]] = {}


async def list_gemini_models(api_key: str) -> list[str]:
    """List text-generation Gemini models available to this key (cached 10 min). Model names change often,
    so the default is resolved from the live list instead of a hard-coded id."""
    if not api_key:
        return []
    cache_key = hashlib.sha256(api_key.encode()).hexdigest()[:16]
    hit = _gemini_models_cache.get(cache_key)
    if hit and time.time() - hit[0] < (600 if hit[1] else 60):  # 실패(빈 목록)는 60초만 캐시
        return hit[1]
    names: list[str] = []
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{GEMINI_API_BASE}/models", params={"pageSize": 200}, headers={"x-goog-api-key": api_key})
            if resp.status_code == 200:
                for m in resp.json().get("models", []):
                    nm = str(m.get("name", "")).removeprefix("models/")
                    if (
                        nm.startswith("gemini")
                        and "generateContent" in (m.get("supportedGenerationMethods") or [])
                        and not any(x in nm for x in _GEMINI_EXCLUDE)
                    ):
                        names.append(nm)
    except Exception:
        names = []
    _gemini_models_cache[cache_key] = (time.time(), names)
    return names


def _gemini_thinking_config(types_mod: Any, model: str) -> Any:
    """Minimal-thinking config per model generation (3.5+ rejects thinking_budget; pro 2.5 can't disable)."""
    ver = _gemini_version(model)
    if "flash-latest" in model or "flash-lite-latest" in model or ver >= 3.0:
        return types_mod.ThinkingConfig(thinking_level="MINIMAL" if "flash" in model else "LOW")
    if ver >= 2.5 and "flash" in model:
        return types_mod.ThinkingConfig(thinking_budget=0)
    return None


def _gemini_version(name: str) -> float:
    m = re.match(r"gemini-(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else 0.0


def pick_gemini_model(available: list[str], requested: str | None = None) -> str:
    """requested(운영진 선택) → GEMINI_MODEL env → gemini-flash-latest(구글 관리 별칭) → 최신 안정 flash
    → 최신 flash-lite → 아무 모델 → 레거시 기본값."""
    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    for cand in (requested, env_model):
        if cand and (not available or cand in available):
            return cand
    if "gemini-flash-latest" in available:
        return "gemini-flash-latest"
    stable = [n for n in available if "preview" not in n and "exp" not in n] or available
    flash = sorted([n for n in stable if re.fullmatch(r"gemini-\d+(?:\.\d+)?-flash(?:-\d+)?", n)], key=_gemini_version, reverse=True)
    lite = sorted([n for n in stable if "flash-lite" in n], key=_gemini_version, reverse=True)
    for group in (flash, lite, sorted(stable, key=_gemini_version, reverse=True)):
        if group:
            return group[0]
    return env_model or "gemini-2.5-flash"


class AgentRuntime:
    """Stateful session configuration + async LLM orchestration with deterministic guardrails."""

    def __init__(self) -> None:
        self.provider: str = "auto"  # auto | ollama | gemini | openai | anthropic | grounded
        self.model: str = ""
        self.api_keys: dict[str, str] = {}
        self.allow_ollama_fallback: bool = True  # 클라우드 LLM 실패 시 로컬 Ollama 대체 (평가 시 False로 순수 측정)
        self._trace_lock = threading.Lock()
        self.traces: list[dict[str, Any]] = self._load_traces_from_disk()
        self.policy: dict[str, Any] = {
            "preset": "recommended",        # conservative | recommended | responsive
            "auto_answer_enabled": True,
            "confidence_mode": "balanced",  # balanced | strict
            "block_high_risk_auto": True,   # D1/D2-a/C (39.1%) 자동답변 차단
            "entailment_gate_enabled": True,  # Stage-1 이진 LLM 함의(Entailment) 게이트 (OOD 안전율 92.5% 검증)
            "escalate_contradiction_c": True,
            "require_d1_slots": True,       # D1 불완전 문의 역질문 슬롯 수집
            "prioritize_live_faq": True,    # 사후 수정·실시간 FAQ 우선 인용
            "isolate_noise": True,          # 비-Q&A(66.4%)·스팸 자동 격리
            "mail_faq_feedback": True,      # 메일 회신 시 익명 FAQ 환류 기본 ON
            "blocked_keywords": [],         # AI가 답하지 않고 바로 운영진으로 넘길 금칙 주제/단어
            "handoff_message": "해당 문의는 운영진 확인이 필요해 담당자에게 바로 전달했습니다. 확인 후 답변드리겠습니다.",
            "allowed_sources": {            # AI가 참고할 자료 범위
                "announcement": True,
                "live_faq": True,
                "past_qa": True,
                "cross_comp": True,
            },
            "custom_qa_pairs": [],          # 전역 기본 Q&A 쌍 (대회별은 comp['bot_settings']에 저장)
            "global_custom_rules": [],      # 전체 대회 승격된 운영진 커스텀 규칙
            "global_custom_lint_checks": [],  # 전체 대회 승격된 사전 점검 규칙
            "reply_tone": "polite",         # polite | concise
            "bot_name": "DACON AI 봇",
            "cite_sources": True,
            "disclaimer": "※ 공고·기답변 근거 기반 자동 응답입니다. 추가 확인이 필요하면 답글을 남겨주시면 운영진에게 전달됩니다.",
        }

    def _load_traces_from_disk(self) -> list[dict[str, Any]]:
        if not TRACE_LOG_PATH.exists():
            return []
        items: list[dict[str, Any]] = []
        try:
            for line in TRACE_LOG_PATH.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and obj.get("trace_id"):
                        items.append(obj)
                except Exception:
                    continue
        except Exception:
            return []
        return list(reversed(items[-MAX_TRACES_IN_MEMORY:]))

    def record_trace(
        self,
        *,
        trigger: str,
        comp: dict[str, Any],
        title: str,
        body: str,
        analysis: dict[str, Any],
        can_auto: bool,
        used_llm: bool,
        provider: str,
        model: str,
        latency_ms: int,
        answer_text: str,
        steps: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
        post_id: str | None = None,
        actual_staff_reply: str | None = None,
        staff_reply_author: str | None = None,
        staff_reply_time: str | None = None,
        entailment: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record one end-to-end answer pipeline trace in memory + persistent JSONL log."""
        ent_meta = dict(entailment or {"outcome": "not_run"})
        llm_called = bool(used_llm) or ent_meta.get("outcome") in ("pass", "fail", "error")
        clean_staff = str(actual_staff_reply or "")[:2000] if actual_staff_reply else ""
        clean_answer = str(answer_text or "")[:2000]
        trace: dict[str, Any] = {
            "trace_id": f"TRC-{uuid.uuid4().hex[:8].upper()}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "trigger": trigger,
            "comp_id": comp.get("id", ""),
            "comp_title": str(comp.get("title") or comp.get("id") or "")[:90],
            "post_id": str(post_id) if post_id else None,
            "question_title": str(title or "")[:300],
            "question_body": str(body or "")[:4000],
            "actual_staff_reply": clean_staff,
            "staff_reply_author": str(staff_reply_author or "")[:80] if clean_staff and staff_reply_author else "",
            "staff_reply_time": str(staff_reply_time or "")[:40] if clean_staff and staff_reply_time else "",
            "has_actual_staff_reply": bool(clean_staff.strip()),
            "factual_overlap": _compute_factual_overlap(clean_answer, clean_staff),
            "retrieval_mode": analysis.get("retrieval_mode") or "lexical_tfidf",
            "route": analysis.get("route") or "",
            "route_label": analysis.get("route_label") or "",
            "decision_state": analysis.get("decision_state") or ("auto_answer" if can_auto else "escalate_review"),
            "blocking_gate": analysis.get("blocking_gate"),
            "can_auto_answer": bool(can_auto),
            "used_llm": bool(used_llm),
            "provider": provider,
            "model": model,
            "latency_ms": int(latency_ms),
            # LLM 실제 호출 여부(G5 검증 또는 답변 생성). "grounded" = LLM 없이 규칙·근거 인용만 사용.
            "llm_mode": "llm" if llm_called else "grounded",
            "entailment": ent_meta,
            "decision_gates": analysis.get("decision_gates") or [],
            "policy_provenance": analysis.get("policy_provenance") or {},
            "domain_context": analysis.get("domain_context") or {},
            # Announcement version/modified date at answer time (evidence provenance for reviewers)
            "ann_version": {**CompetitionHub.announcement_version(comp), "recorded": True},
            "ann_hits": [
                {
                    "section": a.get("section", ""),
                    "section_key": a.get("section_key", ""),
                    "section_modified_at": str(
                        (comp.get("section_modified_at") or {}).get(a.get("section_key", "")) or ""
                    ),
                    "score": a.get("score", 0.0),
                    "lexical_score": a.get("lexical_score", a.get("score", 0.0)),
                    "rank_score": a.get("rank_score", a.get("score", 0.0)),
                    "semantic_score": a.get("semantic_score"),
                    "excerpt": str(a.get("text") or "")[:180],
                    # Full cited passage (verbatim announcement text) for the evidence-clause view
                    "text": str(a.get("text") or "")[:1500],
                }
                for a in (analysis.get("ann_hits") or [])[:3]
            ],
            "eligibility_clause": (
                {
                    "text": str(analysis["eligibility_clause"].get("text") or "")[:1500],
                    "changed_notice": bool(analysis["eligibility_clause"].get("changed_notice")),
                    "truncated": bool(analysis["eligibility_clause"].get("truncated")),
                }
                if isinstance(analysis.get("eligibility_clause"), dict)
                else None
            ),
            "intra_hits": [
                {
                    "title": h.get("title", ""),
                    "source_kind": h.get("source_kind", "past_qa"),
                    "score": h.get("score", 0.0),
                    "lexical_score": h.get("lexical_score", h.get("score", 0.0)),
                    "rank_score": h.get("rank_score", h.get("score", 0.0)),
                    "semantic_score": h.get("semantic_score"),
                    "excerpt": str(h.get("answer") or "")[:180],
                }
                for h in (analysis.get("intra_hits") or [])[:3]
            ],
            "storage_policy": analysis.get("storage_policy") or {},
            "steps": list(steps or []),
            "citations": list(citations or [])[:4],
            "answer_preview": clean_answer,
        }
        with self._trace_lock:
            self.traces.insert(0, trace)
            self.traces = self.traces[:MAX_TRACES_IN_MEMORY]
            try:
                TRACE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                with TRACE_LOG_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return trace

    def get_traces(
        self,
        cid: str | None = None,
        limit: int = 200,
        hub: CompetitionHub | None = None,
    ) -> dict[str, Any]:
        with self._trace_lock:
            all_items = list(self.traces)
        filtered = [t for t in all_items if (not cid or t.get("comp_id") == cid)]
        post_index: dict[tuple[str, str], dict[str, Any]] = {}
        if hub is not None:
            for comp_id, comp_obj in hub.competitions.items():
                if cid and comp_id != cid:
                    continue
                for post in comp_obj.get("posts") or []:
                    post_index[(comp_id, str(post.get("id", "")))] = post

        enriched: list[dict[str, Any]] = []
        gate_blocks = {"G1": 0, "G2": 0, "G3": 0, "G4": 0, "G5": 0}
        auto_cnt = urgent_cnt = esc_cnt = hybrid_cnt = llm_cnt = g5_err_cnt = 0
        auto_with_staff = auto_without_staff = with_staff_total = 0
        auto_overlap_scores: list[float] = []
        lat_sum = 0
        for raw_t in filtered:
            t = dict(raw_t)
            staff_reply = str(t.get("actual_staff_reply") or "").strip()
            staff_author = str(t.get("staff_reply_author") or "").strip()
            staff_time = str(t.get("staff_reply_time") or "").strip()
            pid = str(t.get("post_id") or "").strip()
            tcid = str(t.get("comp_id") or "").strip()
            if pid and tcid and (tcid, pid) in post_index:
                post_obj = post_index[(tcid, pid)]
                staff_reps = [
                    r for r in (post_obj.get("replies") or [])
                    if r.get("is_staff") and str(r.get("text") or "").strip()
                ]
                if staff_reps:
                    # Pick the first original staff reply unless none was stored yet (or pick latest live reply)
                    chosen_rep = staff_reps[-1] if not staff_reply else staff_reps[0]
                    if not staff_reply:
                        staff_reply = str(chosen_rep.get("text") or "").strip()[:2000]
                    if not staff_author:
                        staff_author = str(chosen_rep.get("author") or "운영진").strip()[:80]
                    if not staff_time:
                        staff_time = str(chosen_rep.get("time") or "").strip()[:40]
                    t["actual_staff_reply_count"] = len(staff_reps)
            if not isinstance(t.get("ann_version"), dict) and hub is not None and tcid in hub.competitions:
                # 구버전 기록: 답변 시점 버전이 없으므로 현재 공고 기준임을 명시(recorded=False)
                t["ann_version"] = {**CompetitionHub.announcement_version(hub.competitions[tcid]), "recorded": False}
            t["actual_staff_reply"] = staff_reply
            t["staff_reply_author"] = staff_author
            t["staff_reply_time"] = staff_time
            t["has_actual_staff_reply"] = bool(staff_reply)
            if staff_reply:
                with_staff_total += 1
                ov = t.get("factual_overlap")
                if not isinstance(ov, dict) or "score" not in ov:
                    ov = _compute_factual_overlap(str(t.get("answer_preview") or ""), staff_reply)
                    t["factual_overlap"] = ov
            else:
                t["factual_overlap"] = None

            if not t.get("llm_mode"):
                # 구버전 기록 호환: 답변 생성 LLM 사용 또는 G5가 실제 LLM으로 판정된 경우
                g5_old = next((g for g in t.get("decision_gates") or [] if g.get("gate_id") == "G5"), {})
                g5_llm = g5_old.get("status") in ("pass", "fail") and "LLM 함의" in str(g5_old.get("reason") or "")
                t["llm_mode"] = "llm" if (t.get("used_llm") or g5_llm) else "grounded"
            if t["llm_mode"] == "llm":
                llm_cnt += 1
            if (t.get("entailment") or {}).get("outcome") == "error":
                g5_err_cnt += 1

            st = t.get("decision_state")
            is_auto = bool(t.get("can_auto_answer") or st == "auto_answer")
            if is_auto:
                auto_cnt += 1
                if staff_reply:
                    auto_with_staff += 1
                    if isinstance(t.get("factual_overlap"), dict):
                        auto_overlap_scores.append(float(t["factual_overlap"]["score"]))
                else:
                    auto_without_staff += 1
            elif st == "urgent_block":
                urgent_cnt += 1
            else:
                esc_cnt += 1
            bg = t.get("blocking_gate")
            if bg in gate_blocks:
                gate_blocks[bg] += 1
            if str(t.get("retrieval_mode") or "").startswith("hybrid_"):
                hybrid_cnt += 1
            lat_sum += int(t.get("latency_ms") or 0)
            enriched.append(t)
        total = len(enriched)
        return {
            "traces": enriched[: max(1, min(limit, MAX_TRACES_IN_MEMORY))],
            "stats": {
                "total": total,
                "auto_answered": auto_cnt,
                "auto_with_staff": auto_with_staff,
                "auto_without_staff": auto_without_staff,
                "with_staff_total": with_staff_total,
                "avg_auto_factual_overlap": (
                    round(sum(auto_overlap_scores) / len(auto_overlap_scores), 4)
                    if auto_overlap_scores
                    else None
                ),
                "escalated": esc_cnt,
                "urgent_blocked": urgent_cnt,
                "hybrid_count": hybrid_cnt,
                "llm_count": llm_cnt,
                "g5_error_count": g5_err_cnt,
                "avg_latency_ms": round(lat_sum / total, 1) if total else 0.0,
                "gate_blocks": gate_blocks,
            },
            "log_path": "data/pipeline_traces.jsonl",
        }

    def clear_traces(self) -> dict[str, Any]:
        with self._trace_lock:
            self.traces = []
            try:
                if TRACE_LOG_PATH.exists():
                    TRACE_LOG_PATH.unlink()
            except Exception:
                pass
        return self.get_traces()

    def _effective_key(self, provider: str) -> str:
        if self.api_keys.get(provider):
            return self.api_keys[provider]
        if provider == "gemini":
            return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if provider == "openai":
            return os.environ.get("OPENAI_API_KEY") or ""
        if provider == "anthropic":
            return os.environ.get("ANTHROPIC_API_KEY") or ""
        return ""

    async def get_status(self) -> dict[str, Any]:
        ollama_ok, ollama_models = await list_ollama_models()
        active_provider, active_model = await self._resolve_provider(ollama_ok, ollama_models)
        return {
            "configured_provider": self.provider,
            "active_provider": active_provider,
            "active_model": active_model,
            "ollama_available": ollama_ok,
            "ollama_models": ollama_models,
            "gemini_models": await list_gemini_models(self._effective_key("gemini")),
            "policy": dict(self.policy),
            "policy_provenance": dict(LOCKED_POLICY["provenance"]),
            "keys": {
                "gemini": bool(self._effective_key("gemini")),
                "openai": bool(self._effective_key("openai")),
                "anthropic": bool(self._effective_key("anthropic")),
            },
        }

    async def configure(self, payload: dict[str, Any]) -> dict[str, Any]:
        if "provider" in payload and payload.get("provider"):
            prov = str(payload.get("provider")).strip().lower()
            if prov in {"auto", "ollama", "gemini", "openai", "anthropic", "grounded"}:
                self.provider = prov
        if "model" in payload and payload["model"] is not None:
            self.model = str(payload["model"]).strip()
        if payload.get("api_key"):
            key_prov = str(payload.get("provider") or self.provider).strip().lower()
            if key_prov in {"gemini", "openai", "anthropic"}:
                self.api_keys[key_prov] = str(payload["api_key"]).strip()
        pol = payload.get("policy") or {}
        if isinstance(pol, dict):
            if pol.get("preset") in {"conservative", "recommended", "responsive"}:
                self.policy["preset"] = pol["preset"]
            if "auto_answer_enabled" in pol:
                self.policy["auto_answer_enabled"] = bool(pol["auto_answer_enabled"])
            if pol.get("confidence_mode") in {"balanced", "strict"}:
                self.policy["confidence_mode"] = pol["confidence_mode"]
            for bool_k in (
                "block_high_risk_auto",
                "entailment_gate_enabled",
                "escalate_contradiction_c",
                "require_d1_slots",
                "prioritize_live_faq",
                "isolate_noise",
                "mail_faq_feedback",
                "cite_sources",
            ):
                if bool_k in pol:
                    self.policy[bool_k] = bool(pol[bool_k])
            if pol.get("reply_tone") in {"polite", "concise"}:
                self.policy["reply_tone"] = pol["reply_tone"]
            if "bot_name" in pol and str(pol["bot_name"]).strip():
                self.policy["bot_name"] = str(pol["bot_name"]).strip()[:40]
            if "disclaimer" in pol:
                self.policy["disclaimer"] = str(pol["disclaimer"]).strip()[:200]
            if "handoff_message" in pol:
                self.policy["handoff_message"] = str(pol["handoff_message"]).strip()[:300]
            if "blocked_keywords" in pol:
                raw_kw = pol["blocked_keywords"]
                if isinstance(raw_kw, str):
                    kw_list = [x.strip() for x in re.split(r"[,\n]+", raw_kw) if x.strip()]
                elif isinstance(raw_kw, list):
                    kw_list = [str(x).strip() for x in raw_kw if str(x).strip()]
                else:
                    kw_list = []
                self.policy["blocked_keywords"] = kw_list[:30]
            if isinstance(pol.get("allowed_sources"), dict):
                cur_src = dict(self.policy.get("allowed_sources") or {})
                for sk in ("announcement", "live_faq", "past_qa", "cross_comp"):
                    if sk in pol["allowed_sources"]:
                        cur_src[sk] = bool(pol["allowed_sources"][sk])
                self.policy["allowed_sources"] = cur_src
            if isinstance(pol.get("custom_qa_pairs"), list):
                cleaned_pairs = []
                for idx, pair in enumerate(pol["custom_qa_pairs"][:30]):
                    if not isinstance(pair, dict):
                        continue
                    q_txt = str(pair.get("question") or "").strip()[:160]
                    a_txt = str(pair.get("answer") or "").strip()[:600]
                    if q_txt and a_txt:
                        cleaned_pairs.append(
                            {
                                "id": str(pair.get("id") or f"cqa_{idx+1}"),
                                "question": q_txt,
                                "answer": a_txt,
                            }
                        )
                self.policy["custom_qa_pairs"] = cleaned_pairs
            if isinstance(pol.get("global_custom_rules"), list):
                from qa_engine import _clean_comp_bot_settings

                self.policy["global_custom_rules"] = _clean_comp_bot_settings(
                    {"custom_rules": pol["global_custom_rules"]}
                )["custom_rules"]
            if isinstance(pol.get("global_custom_lint_checks"), list):
                from qa_engine import _clean_comp_bot_settings

                self.policy["global_custom_lint_checks"] = _clean_comp_bot_settings(
                    {"custom_lint_checks": pol["global_custom_lint_checks"]}
                )["custom_lint_checks"]
        return await self.get_status()

    def effective_policy_for_comp(
        self, comp: dict[str, Any], override_bs: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Merge global AgentRuntime defaults with per-competition overrides safely."""
        from qa_engine import _clean_comp_bot_settings

        pol = dict(self.policy)
        bs = _clean_comp_bot_settings(override_bs) if override_bs is not None else (comp.get("bot_settings") or {})
        if bs.get("auto_answer_enabled") is not None:
            pol["auto_answer_enabled"] = bool(bs["auto_answer_enabled"])
        if str(bs.get("handoff_message") or "").strip():
            pol["handoff_message"] = str(bs["handoff_message"]).strip()
        if isinstance(bs.get("allowed_sources"), dict):
            pol["allowed_sources"] = dict(bs["allowed_sources"])
        merged_blk: list[str] = []
        for kw in list(pol.get("blocked_keywords") or []) + list(bs.get("blocked_keywords") or []):
            k = str(kw).strip()
            if k and k not in merged_blk:
                merged_blk.append(k)
        pol["blocked_keywords"] = merged_blk
        pol["custom_qa_pairs"] = list(bs.get("custom_qa_pairs") or []) + list(pol.get("custom_qa_pairs") or [])
        pol["custom_rules"] = list(bs.get("custom_rules") or []) + list(pol.get("global_custom_rules") or [])
        pol["custom_lint_checks"] = list(bs.get("custom_lint_checks") or []) + list(
            pol.get("global_custom_lint_checks") or []
        )
        return pol

    async def _gemini_model(self) -> str:
        # self.model은 auto 모드에서 Ollama 모델명일 수 있으므로 gemini-* 일 때만 운영진 선택으로 간주
        req = self.model if (self.model or "").startswith("gemini") else None
        return pick_gemini_model(await list_gemini_models(self._effective_key("gemini")), req)

    async def _resolve_provider(
        self,
        ollama_ok: bool | None = None,
        ollama_models: list[str] | None = None,
    ) -> tuple[str, str]:
        if ollama_ok is None or ollama_models is None:
            ollama_ok, ollama_models = await list_ollama_models()

        if self.provider == "grounded":
            return "grounded", "deterministic-rag"

        if self.provider == "gemini" and self._effective_key("gemini"):
            return "gemini", await self._gemini_model()
        if self.provider == "openai" and self._effective_key("openai"):
            return "openai", self.model or "gpt-4o-mini"
        if self.provider == "anthropic" and self._effective_key("anthropic"):
            return "anthropic", self.model or "claude-3-5-sonnet-latest"
        if self.provider == "ollama" and ollama_ok and ollama_models:
            chosen = self.model if self.model in ollama_models else _pick_default_ollama_model(ollama_models)
            return "ollama", chosen or ollama_models[0]

        if self.provider in EXPLICIT_LLM_PROVIDERS:
            # 운영진이 LLM을 직접 지정했는데 쓸 수 없으면(키 없음/연결 불가) 로컬 Ollama로 대체,
            # Ollama도 없으면 조용히 grounded로 내려가지 않고 "unavailable" → G5 fail-closed.
            if self.provider != "ollama" and ollama_ok and ollama_models:
                return "ollama", _pick_default_ollama_model(ollama_models) or ollama_models[0]
            return "unavailable", f"{self.provider}-unreachable"

        # Auto selection
        if self._effective_key("gemini"):
            return "gemini", await self._gemini_model()
        if self._effective_key("openai"):
            return "openai", self.model or "gpt-4o-mini"
        if self._effective_key("anthropic"):
            return "anthropic", self.model or "claude-3-5-sonnet-latest"
        if ollama_ok and ollama_models:
            chosen = _pick_default_ollama_model(ollama_models)
            return "ollama", chosen or ollama_models[0]
        return "grounded", "deterministic-rag"

    async def _generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 420,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        ollama_ok, ollama_models = await list_ollama_models()
        provider, model = await self._resolve_provider(ollama_ok, ollama_models)
        if provider == "unavailable":
            return {
                "ok": False,
                "text": "",
                "provider": provider,
                "model": model,
                "latency_ms": 0,
                "error": f"지정한 LLM({self.provider}) 연결 불가 · 대체 Ollama 없음",
            }
        gen = await self._generate_with(provider, model, system_prompt, user_prompt, max_tokens, json_mode, temperature)
        if gen["ok"] or provider in ("ollama", "grounded") or not (ollama_ok and ollama_models) or not self.allow_ollama_fallback:
            return gen
        # 클라우드 LLM 호출 실패(네트워크·쿼터·키 오류 등) → 로컬 Ollama로 1회 대체 호출
        fb_model = _pick_default_ollama_model(ollama_models) or ollama_models[0]
        fb = await self._generate_with("ollama", fb_model, system_prompt, user_prompt, max_tokens, json_mode, temperature)
        fb["fallback_from"] = f"{provider}:{model}"
        fb["fallback_error"] = str(gen.get("error") or "")[:200]
        fb["latency_ms"] = int(fb.get("latency_ms") or 0) + int(gen.get("latency_ms") or 0)
        return fb

    async def _generate_with(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 420,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if provider == "grounded":
            return {
                "ok": False,
                "text": "",
                "provider": provider,
                "model": model,
                "latency_ms": 0,
                "error": "grounded-only mode",
            }
        try:
            if provider == "ollama":
                req_body: dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                }
                if json_mode:
                    req_body["format"] = "json"
                if any(tag in model.lower() for tag in ("gemma4", "qwen3", "deepseek-r1")):
                    req_body["think"] = False
                async with httpx.AsyncClient(timeout=35.0) as client:
                    resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=req_body)
                    resp.raise_for_status()
                    data = resp.json()
                    txt = str(data.get("message", {}).get("content") or "").strip()
                    if not txt:
                        raise RuntimeError("Empty content returned by Ollama")
            elif provider == "gemini":
                from google import genai
                from google.genai import types

                # 모델 목록(list_gemini_models)과 같은 API 버전을 써야 별칭(gemini-flash-latest 등)이 404 나지 않음
                client = genai.Client(
                    api_key=self._effective_key("gemini"),
                    http_options=types.HttpOptions(api_version=GEMINI_API_VERSION),
                )
                # Gemini 2.5+ 는 기본 thinking 토큰이 max_output_tokens를 같이 소모 → 짧은 한도에서 빈 응답.
                # thinking을 최소화하고(3.x+: thinking_level, 2.5: thinking_budget=0), 출력 한도에 여유를 둔다.
                base_cfg: dict[str, Any] = {
                    "temperature": temperature,
                    "max_output_tokens": max(max_tokens, 1024),
                    **({"response_mime_type": "application/json"} if json_mode else {}),
                }
                # thinking 설정 후보를 순서대로 시도: 세대별 권장값 → budget 0 → 설정 없음
                think_opts: list[Any] = []
                for build in (
                    lambda: _gemini_thinking_config(types, model),
                    lambda: types.ThinkingConfig(thinking_budget=0),
                ):
                    try:
                        cfg_obj = build()  # 구버전 SDK는 필드 미지원 → 해당 후보만 건너뜀
                    except Exception:
                        cfg_obj = None
                    if cfg_obj is not None and cfg_obj not in think_opts:
                        think_opts.append(cfg_obj)
                think_opts.append(None)
                resp = None
                for i, think in enumerate(think_opts):
                    try:
                        resp = await client.aio.models.generate_content(
                            model=model,
                            contents=f"{system_prompt}\n\n{user_prompt}",
                            config=types.GenerateContentConfig(**base_cfg, **({"thinking_config": think} if think else {})),
                        )
                        break
                    except Exception as exc:
                        # thinking 설정 거부일 때만 다음 후보로, 그 외 오류(쿼터·키 등)는 즉시 실패
                        if i == len(think_opts) - 1 or "think" not in str(exc).lower():
                            raise
                txt = str(resp.text or "").strip()
                if not txt:
                    cands = getattr(resp, "candidates", None) or []
                    fin = getattr(cands[0], "finish_reason", None) if cands else None
                    block = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
                    raise RuntimeError(f"Gemini 빈 응답 (model={model}, finish_reason={fin}, block_reason={block})")
            elif provider == "openai":
                from openai import AsyncOpenAI

                client = AsyncOpenAI(api_key=self._effective_key("openai"))
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **({"response_format": {"type": "json_object"}} if json_mode else {}),
                )
                txt = str(resp.choices[0].message.content or "").strip()
            elif provider == "anthropic":
                from anthropic import AsyncAnthropic

                client = AsyncAnthropic(api_key=self._effective_key("anthropic"))
                resp = await client.messages.create(
                    model=model,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                txt = "".join(
                    block.text for block in resp.content if getattr(block, "type", "") == "text"
                ).strip()
            else:
                txt = ""

            return {
                "ok": bool(txt),
                "text": txt,
                "provider": provider,
                "model": model,
                "latency_ms": round((time.perf_counter() - t0) * 1000),
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "text": "",
                "provider": provider,
                "model": model,
                "latency_ms": round((time.perf_counter() - t0) * 1000),
                "error": str(exc),
            }

    async def verify_entailment(
        self,
        comp: dict[str, Any],
        analysis: dict[str, Any],
        title: str,
        body: str,
    ) -> dict[str, Any]:
        """Stage-1 Binary Entailment Gate: verifies if Context DB + Announcement explicitly entail the question.

        Strictly binary (entailed: true/false) per OOD Hold-out 50 findings (p=0.0075):
        LLM NEVER overrides 5-Way sub-routing (D2a vs D2b vs C); it only vetoes unsupported A/B auto-answers.
        """
        provider, _ = await self._resolve_provider()
        if provider == "grounded":
            return {"checked": False, "entailed": True, "reason": "grounded-only mode (deterministic guard active)"}

        dctx = analysis.get("domain_context") or {}
        ctx_lines: list[str] = [
            f"대회명: {comp['title']} (유형: {dctx.get('comp_type', 'unknown')})",
        ]
        if dctx.get("explicit_rules"):
            ctx_lines.append(
                "[Context DB 명시규칙]\n"
                + "\n".join(
                    f"- [{r['concept_id']}|{r['source_section']}|{r['polarity']}] {r['excerpt']}"
                    for r in dctx["explicit_rules"][:3]
                )
            )
        if dctx.get("rule_gaps"):
            ctx_lines.append(
                "[Context DB 공고 누락 경보]\n"
                + "\n".join(f"- [{g['concept_id']}] {g['reason']}" for g in dctx["rule_gaps"][:3])
            )
        for h in (analysis.get("intra_hits") or [])[:2]:
            ctx_lines.append(f"[기답변/FAQ: {h['title']}]\n{h['answer'][:220]}")
        for a in (analysis.get("ann_hits") or [])[:2]:
            ctx_lines.append(f"[공고 원문 - {a['section']}]\n{a['text'][:240]}")

        sys_prompt = (
            "당신은 AI 경진대회 공고 함의(Entailment) 이진 검증기입니다.\n"
            "제공된 [Context DB 명시규칙·공고 원문·기답변/FAQ]에 참가자 질문의 핵심 조건에 대한 명확한 답이 **직접 명시되어 있는지**만 판정하세요.\n"
            "규칙:\n"
            "1. 근거에 명확히 적혀 있어 추측 없이 그대로 답할 수 있으면 entailed=true.\n"
            "2. 특정 기법·라이선스·예외 자격·공고 누락(RuleGap) 등 유권해석이나 운영진 확인이 조금이라도 필요하면 반드시 entailed=false.\n"
            '3. 반드시 JSON 객체 하나만 출력하세요: {"entailed": true|false, "reason": "한국어 1문장 근거(60자 이내, 근거 원문 복사 금지)"}'
        )
        user_prompt = (
            "\n\n".join(ctx_lines)
            + f"\n\n=== 참가자 질문 ===\n제목: {title}\n본문: {body[:400] if body.strip() else '(없음)'}"
        )
        # LLM이 구성돼 있는데 검증이 실패하면 호출부에서 fail-closed(운영진 이관) 처리한다.
        # 과거 실패 원인: max_tokens=110에서 긴 한국어 reason이 잘려 JSON이 닫히지 않음 → JSON 모드 + 토큰 상향 + 1회 재시도.
        last_err = ""
        total_ms = 0
        gen: dict[str, Any] = {"provider": provider, "model": ""}
        for attempt in (1, 2):
            gen = await self._generate(sys_prompt, user_prompt, max_tokens=220, json_mode=True, temperature=0.0)
            total_ms += int(gen.get("latency_ms") or 0)
            if not gen["ok"]:
                last_err = f"LLM 호출 실패: {gen.get('error') or 'empty'}"
                continue
            parsed = _parse_entailment(gen["text"])
            if parsed is None:
                last_err = "응답 JSON 해석 실패"
                continue
            entailed, reason = parsed
            return {
                "checked": True,
                "entailed": entailed,
                "reason": (reason or ("근거 일치 확인" if entailed else "근거 미명시 — 운영진 확인 필요"))[:160],
                "provider": gen["provider"],
                "model": gen["model"],
                "latency_ms": total_ms,
                "attempts": attempt,
                "fallback_from": gen.get("fallback_from"),
            }
        return {
            "checked": False,
            "entailed": False,
            "error": True,
            "reason": f"{last_err[:120]} (2회 시도)",
            "provider": gen.get("provider"),
            "model": gen.get("model"),
            "latency_ms": total_ms,
            "attempts": 2,
            "fallback_from": gen.get("fallback_from"),
        }

    async def verify_eligibility(
        self,
        comp: dict[str, Any],
        clause: str,
        title: str,
        body: str,
    ) -> dict[str, Any]:
        """Quote-then-verify eligibility gate (G5 variant for 참가자격 questions).

        The LLM only classifies (eligible/ineligible/unclear) and copies the deciding clause phrase verbatim.
        Code then requires (a) the quote to exist in the announcement clause and (b) the quote to share an
        informative token with the question's own status words. Anything else → entailed=False (held).
        """
        provider, _ = await self._resolve_provider()
        if provider == "grounded":
            return {"checked": False, "entailed": False, "reason": "grounded-only mode (참가 자격은 운영진 확인)"}
        sys_prompt = (
            "당신은 대회 참가 자격 판정기입니다. [참가자격 조항]만 보고 질문자의 신분이 참가 가능한지 판정하세요.\n"
            "규칙:\n"
            "1. 질문자의 신분·상황을 가리키는 단어가 조항에 그대로 등장해 가능/불가가 바로 정해지면 eligible 또는 ineligible.\n"
            "2. 조항에 없는 신분을 해석·추론해야 하거나 조건이 여러 개라 확신이 없으면 반드시 unclear.\n"
            "3. quote에는 판정 근거가 된 조항 구절을 글자 그대로(10~60자) 복사하세요. 바꾸거나 요약하지 마세요.\n"
            '4. JSON 하나만 출력: {"verdict": "eligible|ineligible|unclear", "quote": "조항 원문 구절", "reason": "한국어 1문장(60자 이내)"}'
        )
        user_prompt = (
            f"대회명: {comp.get('title', '')}\n[참가자격 조항]\n{clause[:1500]}\n\n"
            f"=== 참가자 질문 ===\n제목: {title}\n본문: {body[:400] if body.strip() else '(없음)'}"
        )
        norm = lambda s: re.sub(r"\s+", "", s or "")  # noqa: E731
        clause_n = norm(clause)
        # Status words only: generic eligibility vocabulary must not satisfy the overlap check
        elig_generic = {"참여", "참가", "가능", "불가", "신청", "대상", "자격", "조건", "요건", "규정", "여부", "본대", "대회", "해당", "경우"}
        q_toks = informative_tokens(f"{title} {body}") - elig_generic
        total_ms, last_err = 0, ""
        gen: dict[str, Any] = {"provider": provider, "model": ""}
        for attempt in (1, 2):
            gen = await self._generate(sys_prompt, user_prompt, max_tokens=240, json_mode=True, temperature=0.0)
            total_ms += int(gen.get("latency_ms") or 0)
            if not gen["ok"]:
                last_err = f"LLM 호출 실패: {gen.get('error') or 'empty'}"
                continue
            data = _extract_json_dict(gen["text"])
            verdict = str(data.get("verdict") or "").strip().lower()
            if verdict not in ("eligible", "ineligible", "unclear"):
                last_err = "응답 JSON 해석 실패"
                continue
            quote = str(data.get("quote") or "").strip().strip('"')
            reason = str(data.get("reason") or "").strip()
            quote_ok = len(norm(quote)) >= 6 and norm(quote) in clause_n
            status_ok = bool((informative_tokens(quote) - elig_generic) & q_toks)
            ok = verdict != "unclear" and quote_ok and status_ok
            why = (
                reason if ok
                else ("조항만으로 판단 불가(unclear)" if verdict == "unclear"
                      else "인용 구절이 공고 조항에 없음" if not quote_ok
                      else "인용 구절이 질문자 신분과 직접 맞닿지 않음") + (f" — {reason}" if reason else "")
            )
            return {
                "checked": True,
                "entailed": ok,
                "verdict": verdict,
                "quote": quote[:120],
                "reason": why[:160],
                "provider": gen["provider"],
                "model": gen["model"],
                "latency_ms": total_ms,
                "attempts": attempt,
                "fallback_from": gen.get("fallback_from"),
            }
        return {
            "checked": False,
            "entailed": False,
            "error": True,
            "reason": f"{last_err[:120]} (2회 시도)",
            "provider": gen.get("provider"),
            "model": gen.get("model"),
            "latency_ms": total_ms,
            "attempts": 2,
            "fallback_from": gen.get("fallback_from"),
        }

    async def run_participant_agent(
        self,
        hub: CompetitionHub,
        cid: str,
        title: str,
        body: str,
        slots: dict[str, Any] | None = None,
        allow_llm: bool = True,
        override_bs: dict[str, Any] | None = None,
        trigger: str = "participant_ask",
        post_id: str | None = None,
        actual_staff_reply: str | None = None,
        staff_reply_author: str | None = None,
        staff_reply_time: str | None = None,
        exclude_post_id: str | None = None,
    ) -> dict[str, Any]:
        """Run tool-assisted participant Q&A agent with explicit safety & storage guardrails."""
        comp = hub.competitions.get(cid)
        if not comp:
            raise KeyError(f"Competition not found: {cid}")

        eff = self.effective_policy_for_comp(comp, override_bs=override_bs)
        t0 = time.perf_counter()
        analysis = hub.analyze_question(
            cid,
            title,
            body,
            slots,
            prioritize_live_faq=bool(eff.get("prioritize_live_faq", True)),
            allowed_sources=eff.get("allowed_sources"),
            blocked_keywords=eff.get("blocked_keywords"),
            custom_qa_pairs=eff.get("custom_qa_pairs"),
            handoff_message=eff.get("handoff_message"),
            custom_rules=eff.get("custom_rules"),
            exclude_post_id=exclude_post_id,
        )
        if not eff.get("require_d1_slots", True):
            analysis["required_slots"] = []
        steps: list[dict[str, Any]] = []

        ann_count = len(analysis.get("ann_hits") or [])
        intra_count = len(analysis.get("intra_hits") or [])
        cross_count = len(analysis.get("cross_hits") or [])
        top_ann = analysis["ann_hits"][0] if ann_count else None
        top_intra = analysis["intra_hits"][0] if intra_count else None

        steps.append(
            {
                "tool": "rag_search",
                "title": "공고 본문 · 실시간 FAQ 검색",
                "status": "done",
                "detail": (
                    f"공고 조항 {ann_count}건"
                    + (f" (최고 일치 {round(top_ann['score']*100)}% · {top_ann['section']})" if top_ann else "")
                    + f", 기존 답변/FAQ {intra_count}건"
                    + (f" (최고 유사도 {round(top_intra['score']*100)}%)" if top_intra else "")
                    + f", 타 대회 선례 {cross_count}건 탐색"
                ),
            }
        )

        route = analysis["route"]
        sp = analysis["storage_policy"]
        top_intra_score = top_intra["score"] if top_intra else 0.0
        top_ann_score = top_ann["score"] if top_ann else 0.0
        t_cfg = LOCKED_POLICY["thresholds"]
        gates = analysis.get("decision_gates") or []
        gate_by_id = {g["gate_id"]: g for g in gates}

        can_auto = bool(analysis.get("ai_answer_eligible")) and bool(eff.get("auto_answer_enabled", True))
        if not analysis.get("blocked_keyword") and not can_auto and bool(eff.get("auto_answer_enabled", True)):
            if route in ("D2a_유권해석_상황안내", "D2b_공고누락_보편규칙") and not eff.get("block_high_risk_auto", True):
                can_auto = (top_intra_score >= float(t_cfg["relaxed_d2_intra_min"])) or (
                    top_ann_score >= float(t_cfg["relaxed_d2_ann_min"])
                )
            elif route == "C_공고모순_누락" and not eff.get("escalate_contradiction_c", True):
                can_auto = top_ann_score >= float(t_cfg["relaxed_c_ann_min"])
        strict_failed = False
        if can_auto and eff.get("confidence_mode") == "strict":
            can_auto = (top_intra_score >= float(t_cfg["strict_intra_min"])) or (
                top_ann_score >= float(t_cfg["strict_ann_min"])
            )
            strict_failed = not can_auto
        analysis["ai_answer_eligible"] = can_auto
        if strict_failed and "G4" in gate_by_id:
            g4_reason = (
                f"엄격(strict) 근거 임계값 미달 (공고 {round(top_ann_score*100)}%<{round(float(t_cfg['strict_ann_min'])*100)}%, "
                f"기답변 {round(top_intra_score*100)}%<{round(float(t_cfg['strict_intra_min'])*100)}%)"
            )
            gate_by_id["G4"]["status"] = "fail"
            gate_by_id["G4"]["reason"] = g4_reason
            gate_by_id["G4"]["counter_evidence"] = "balanced 기준은 충족했으나 strict 운영 정책으로 차단"
            gate_by_id["G4"]["evidence_id"] = make_evidence_id("G4", cid, title.strip(), "fail", g4_reason)
            analysis["blocking_gate"] = "G4"
            if "G5" in gate_by_id:
                gate_by_id["G5"]["status"] = "skipped"
                gate_by_id["G5"]["reason"] = "선행 게이트(G4 strict) 차단으로 LLM 함의 검증 생략"
        # Eligibility fast-path: promote a held eligibility candidate ONLY on a real LLM entailment pass.
        # grounded/offline, LLM errors, strict mode, or a disabled gate keep it held (fail-closed).
        elig_ent: dict[str, Any] | None = None
        elig_clause_txt = str((analysis.get("eligibility_clause") or {}).get("text") or "")
        if (
            not can_auto
            and bool(eff.get("eligibility_auto_answer", ELIGIBILITY_AUTO_ANSWER_DEFAULT))
            and analysis.get("eligibility_candidate")
            and elig_clause_txt
            and allow_llm
            and bool(eff.get("auto_answer_enabled", True))
            and bool(eff.get("entailment_gate_enabled", True))
            and eff.get("confidence_mode") != "strict"
        ):
            elig_ent = await self.verify_eligibility(comp, elig_clause_txt, title, body)
            if elig_ent.get("checked") and elig_ent.get("entailed"):
                can_auto = True
                analysis["ai_answer_eligible"] = True
                analysis["deflectable"] = True
                analysis["blocking_gate"] = None
                analysis["route"] = "A_B_공고기반_기답변"
                analysis["route_label"] = "A/B · 참가 자격 조항 직접 확인 (LLM 함의 통과)"
                analysis["storage_policy"] = {
                    "target": "none",
                    "label": "저장 기준: 이미 공고 참가자격 조항에 존재",
                    "reason": "공고에 명시된 참가 자격 조항으로 바로 답할 수 있는 질문입니다.",
                }
                for gid in ("G3", "G4"):
                    if gid in gate_by_id and gate_by_id[gid]["status"] != "pass":
                        gate_by_id[gid]["status"] = "pass"
                        gate_by_id[gid]["reason"] = "참가 자격 조항 직접 매칭 (어휘 임계값 대신 공고 조항 근거 + G5 판정)"
                        gate_by_id[gid]["counter_evidence"] = ""
                        gate_by_id[gid]["evidence_id"] = make_evidence_id(gid, cid, title.strip(), "pass", gate_by_id[gid]["reason"])
                g5_status, g5_reason = "pass", f"참가 자격 조항 LLM 함의 통과 ({elig_ent.get('model')}): {elig_ent['reason']}"
            else:
                is_err = bool(elig_ent.get("error"))
                g5_status = "fail" if (elig_ent.get("checked") or is_err) else "skipped"
                g5_reason = (
                    f"참가 자격 조항 LLM 함의 {'검증 오류' if is_err else '부결'} ({elig_ent.get('model')}): {elig_ent['reason']} → 운영진 확인"
                    if g5_status == "fail"
                    else f"LLM 미연결({elig_ent.get('reason', 'offline')}) — 참가 자격 후보는 운영진 확인"
                )
            if "G5" in gate_by_id:
                gate_by_id["G5"]["status"] = g5_status
                gate_by_id["G5"]["reason"] = g5_reason
                gate_by_id["G5"]["evidence_id"] = make_evidence_id("G5", cid, title.strip(), g5_status, g5_reason)
            route = analysis["route"]
            sp = analysis["storage_policy"]
            steps.append(
                {
                    "tool": "eligibility_gate",
                    "title": f"참가 자격 조항 LLM 판정 {'통과 → 자동답변' if can_auto else '보류 유지'}",
                    "status": "ok" if can_auto else "escalate",
                    "detail": f"{elig_ent.get('reason', '')} ({int(elig_ent.get('latency_ms') or 0)}ms)",
                }
            )

        steps.append(
            {
                "tool": "safety_router",
                "title": "질문 유형 · 할루시네이션 가드 판정",
                "status": "ok" if can_auto else "escalate",
                "detail": f"{analysis['route_label']} → {sp['label']}",
            }
        )

        # Stage-1b Decoupled Binary LLM Entailment Gate (only vets A/B candidates; never mutates 5-way sub-routing)
        entailment_meta: dict[str, Any] = {"outcome": "not_run", "provider": None, "model": None, "latency_ms": 0, "attempts": 0}
        if elig_ent is not None:
            entailment_meta = {
                "outcome": (
                    ("pass" if elig_ent.get("entailed") else "fail") if elig_ent.get("checked")
                    else ("error" if elig_ent.get("error") else "not_run")
                ),
                "provider": elig_ent.get("provider"),
                "model": elig_ent.get("model"),
                "latency_ms": int(elig_ent.get("latency_ms") or 0),
                "attempts": int(elig_ent.get("attempts") or 0),
                "fallback_from": elig_ent.get("fallback_from"),
            }
        elif can_auto and allow_llm and bool(eff.get("entailment_gate_enabled", True)):
            ent = await self.verify_entailment(comp, analysis, title, body)
            entailment_meta = {
                "outcome": (
                    ("pass" if ent["entailed"] else "fail") if ent.get("checked")
                    else ("error" if ent.get("error") else "not_run")
                ),
                "provider": ent.get("provider"),
                "model": ent.get("model"),
                "latency_ms": int(ent.get("latency_ms") or 0),
                "attempts": int(ent.get("attempts") or 0),
                "fallback_from": ent.get("fallback_from"),
            }
            # Fail-closed: LLM이 부결했거나, LLM이 구성돼 있는데 검증 자체가 실패(타임아웃·파싱 오류)하면 자동답변 차단.
            if (ent.get("checked") and not ent["entailed"]) or ent.get("error"):
                is_err = bool(ent.get("error"))
                can_auto = False
                analysis["ai_answer_eligible"] = False
                analysis["deflectable"] = False
                analysis["route"] = "D2a_유권해석_상황안내"
                analysis["route_label"] = (
                    "D2-a · AI 함의 검증 불가 (운영진 확인)" if is_err else "D2-a · AI 함의 검증 보류 (운영진 확인)"
                )
                analysis["storage_policy"] = {
                    "target": "faq",
                    "label": "저장 기준: 자주 묻는 질문(FAQ) 저장 (함의 검증 보류)",
                    "reason": ent["reason"],
                }
                analysis["blocking_gate"] = "G5"
                if "G5" in gate_by_id:
                    gate_by_id["G5"]["status"] = "fail"
                    gate_by_id["G5"]["reason"] = (
                        f"LLM 함의 검증 오류 → 안전 차단 ({ent.get('model')}): {ent['reason']}"
                        if is_err
                        else f"이진 LLM 함의 부결 ({ent.get('model')}): {ent['reason']}"
                    )
                    gate_by_id["G5"]["counter_evidence"] = (
                        "LLM 검증 결과를 얻지 못해 통과로 간주하지 않음 (fail-closed)"
                        if is_err
                        else (
                            f"G1~G4 통과(공고 {round(top_ann_score*100)}%·기답변 {round(top_intra_score*100)}%)에도 "
                            "공고 원문 직접 함의 미충족 → 비보상형 보류"
                        )
                    )
                    gate_by_id["G5"]["evidence_id"] = make_evidence_id(
                        "G5", cid, title.strip(), "fail", gate_by_id["G5"]["reason"]
                    )
                sp = analysis["storage_policy"]
                route = analysis["route"]
                steps.append(
                    {
                        "tool": "entailment_gate",
                        "title": (
                            f"LLM 함의 검증 오류 → 운영진 이관 ({ent.get('model')})"
                            if is_err
                            else f"Context DB · LLM 함의 검증 보류 ({ent.get('model')})"
                        ),
                        "status": "escalate",
                        "detail": f"{ent['reason']} ({ent.get('latency_ms', 0)}ms)",
                    }
                )
            elif ent.get("checked"):
                if "G5" in gate_by_id:
                    gate_by_id["G5"]["status"] = "pass"
                    gate_by_id["G5"]["reason"] = f"이진 LLM 함의 통과 ({ent.get('model')}): {ent['reason']}"
                    gate_by_id["G5"]["counter_evidence"] = "반대 근거 없음"
                    gate_by_id["G5"]["evidence_id"] = make_evidence_id(
                        "G5", cid, title.strip(), "pass", gate_by_id["G5"]["reason"]
                    )
                steps.append(
                    {
                        "tool": "entailment_gate",
                        "title": f"Context DB · LLM 함의 검증 통과 ({ent.get('model')})",
                        "status": "ok",
                        "detail": f"{ent['reason']} ({ent.get('latency_ms', 0)}ms)",
                    }
                )
            elif "G5" in gate_by_id:
                gate_by_id["G5"]["status"] = "skipped"
                gate_by_id["G5"]["reason"] = f"LLM 미연결/건너뜀({ent.get('reason', 'offline')}) — G1~G4 결정적 근거 사용"
        elif can_auto and "G5" in gate_by_id and gate_by_id["G5"].get("status") == "pending":
            gate_by_id["G5"]["status"] = "skipped"
            gate_by_id["G5"]["reason"] = "오프라인/Grounded 모드 또는 함의 게이트 OFF — G1~G4 결정적 근거 사용"

        if can_auto:
            analysis["decision_state"] = "auto_answer"
        elif route in ("C_공고모순_누락", "D1_운영진직접개입"):
            analysis["decision_state"] = "urgent_block"
        else:
            analysis["decision_state"] = "escalate_review"

        citations: list[dict[str, str]] = []
        evidence_lines: list[str] = []
        for h in (analysis.get("intra_hits") or [])[:2]:
            kind_lbl = "운영진 등록 Q&A" if h.get("source_kind") == "custom_qa" else "기답변/FAQ"
            ckind = h.get("source_kind") or "faq_or_qa"
            citations.append(
                {
                    "evidence_id": make_evidence_id("CIT", cid, ckind, h["title"]),
                    "kind": ckind,
                    "title": h["title"],
                    "excerpt": h["answer"][:180],
                }
            )
            evidence_lines.append(f"[{kind_lbl}: {h['title']}]\n{h['answer']}")
        for a in (analysis.get("ann_hits") or [])[:2]:
            citations.append(
                {
                    "evidence_id": make_evidence_id("CIT", cid, "announcement", a["section"], a["text"][:80]),
                    "kind": "announcement",
                    "title": a["section"],
                    "excerpt": a["text"][:200],
                }
            )
            evidence_lines.append(f"[공고 원문 - {a['section']}]\n{a['text']}")
        dctx = analysis.get("domain_context") or {}
        if (eff.get("allowed_sources") or {}).get("announcement", True):
            for er in (dctx.get("explicit_rules") or [])[:2]:
                citations.append(
                    {
                        "evidence_id": make_evidence_id("CIT", cid, "explicit_rule", er["concept_id"], er["source_section"]),
                        "kind": "explicit_rule",
                        "title": f"{er['concept_id']} ({er['source_section']})",
                        "excerpt": er["excerpt"][:180],
                    }
                )
                evidence_lines.append(f"[Context DB 명시규칙 - {er['concept_id']} ({er['source_section']})]\n{er['excerpt']}")
        for rr in (dctx.get("resolved_rules") or [])[:1]:
            citations.append(
                {
                    "evidence_id": make_evidence_id("CIT", cid, "resolved_concept", rr["concept_id"]),
                    "kind": "resolved_concept",
                    "title": f"운영진 확정 ({rr['concept_id']})",
                    "excerpt": str(rr.get("answer") or "")[:180],
                }
            )
            evidence_lines.append(f"[운영진 확정 기준 - {rr['concept_id']}]\n{rr.get('answer', '')}")

        used_llm = False
        llm_provider = "grounded"
        llm_model = "deterministic-rag"
        answer_text = ""

        if can_auto:
            if allow_llm and evidence_lines:
                tone_instr = (
                    "2~3문장의 핵심 요점 위주로 간결하게 답변하세요."
                    if self.policy.get("reply_tone") == "concise"
                    else "3~5문장으로 친절하고 정중하게 답변하세요."
                )
                cite_instr = (
                    "3. 답변 첫 부분이나 끝부분에 인용한 근거 섹션명(예: [규칙], [평가기준])을 짧게 명시하세요.\n"
                    if self.policy.get("cite_sources", True)
                    else "3. 근거 내용을 자연스럽게 풀어 설명하세요.\n"
                )
                sys_prompt = (
                    f"당신은 데이콘(DACON)/데이커(DAKER) 대회 공식 공고 기반 Q&A AI 에이전트('{self.policy.get('bot_name', 'DACON AI 봇')}')입니다.\n"
                    "규칙:\n"
                    "1. 반드시 아래 제공된 [공고 원문]과 [기답변/FAQ] 근거 안에 있는 내용만 사용해 한국어로 답변하세요.\n"
                    "2. 근거에 없는 수치, 기한, 예외 허용 여부는 절대 추측하거나 지어내지 마세요.\n"
                    f"{cite_instr}"
                    f"4. {tone_instr}"
                )
                user_prompt = (
                    f"대회명: {comp['title']}\n"
                    f"질문 제목: {title}\n"
                    f"질문 내용: {body or '(없음)'}\n\n"
                    f"=== 검증된 근거 자료 ===\n" + "\n\n".join(evidence_lines)
                )
                gen = await self._generate(sys_prompt, user_prompt, max_tokens=360)
                if gen["ok"]:
                    used_llm = True
                    llm_provider = gen["provider"]
                    llm_model = gen["model"]
                    answer_text = gen["text"]
                    steps.append(
                        {
                            "tool": "llm_synthesis",
                            "title": f"AI 답변 생성 완료 ({llm_provider} · {llm_model})",
                            "status": "done",
                            "detail": f"공고·FAQ 근거 {len(citations)}건을 바탕으로 {gen['latency_ms']}ms 만에 답변 합성 완료",
                        }
                    )
                else:
                    answer_text = analysis["draft_reply"]
                    steps.append(
                        {
                            "tool": "grounded_fallback",
                            "title": "근거 원문 기반 즉시 답변 작성",
                            "status": "done",
                            "detail": f"로컬/클라우드 LLM 미사용 또는 타임아웃({gen.get('error')})으로 검증된 원문 답변 사용",
                        }
                    )
            else:
                answer_text = analysis["draft_reply"]
                steps.append(
                    {
                        "tool": "grounded_synthesis",
                        "title": "공고·기답변 근거 답변 구성",
                        "status": "done",
                        "detail": "검증된 공고 조항 및 기존 공식 답변을 인용해 답변을 구성했습니다.",
                    }
                )
        else:
            # Human escalation — NEVER fabricate rule decisions!
            req_slots = analysis.get("required_slots") or []
            slot_names = ", ".join(s["label"] for s in req_slots)
            if allow_llm:
                sys_prompt = (
                    "당신은 데이콘(DACON) Q&A 트리아지 에이전트입니다.\n"
                    "이 질문은 AI가 임의로 확정 답변할 수 없는 사안(운영진 직접 확인/유권해석/공고누락/개별조치)입니다.\n"
                    "규칙:\n"
                    "1. 절대 질문의 허용 여부나 규정 결론을 임의로 단정 짓지 마세요.\n"
                    "2. 왜 운영진 확인이 필요한지 2문장으로 명확히 안내하고,\n"
                    "3. 답변 후 어디에 반영될 예정인지(FAQ 또는 공고 본문, 또는 개별 메일/조치)와 추가로 적어야 할 정보만 부드럽게 안내하세요."
                )
                user_prompt = (
                    f"질문 제목: {title}\n질문 내용: {body}\n"
                    f"분류: {analysis['route_label']}\n"
                    f"처리/저장 기준: {sp['label']} ({sp['reason']})\n"
                    f"필요 입력 정보: {slot_names or '없음'}"
                )
                gen = await self._generate(sys_prompt, user_prompt, max_tokens=260)
                if gen["ok"]:
                    used_llm = True
                    llm_provider = gen["provider"]
                    llm_model = gen["model"]
                    answer_text = gen["text"]
            if not answer_text:
                slot_hint = f"\n• 함께 남겨주실 정보: {slot_names}" if slot_names else ""
                answer_text = (
                    f"이 문의는 AI가 임의로 판단할 수 없는 [{analysis['route_label']}] 사안으로 확인되었습니다.\n"
                    f"{sp['reason']}{slot_hint}\n"
                    f"아래 '운영진에게 질문 등록'을 누르시면 운영진 검토 큐에 근거·초안과 함께 바로 전달됩니다."
                )
            steps.append(
                {
                    "tool": "human_handoff",
                    "title": "할루시네이션 차단 · 운영진 전달 준비",
                    "status": "escalate",
                    "detail": (
                        f"AI 단독 답변 보류 ({route})"
                        + (f" · 필수 슬롯 {len(req_slots)}개 요청" if req_slots else "")
                        + (f" · {llm_model}" if used_llm else "")
                    ),
                }
            )

        # Eligibility auto-answers always carry the verbatim announcement clause for participant self-check
        if can_auto and elig_ent is not None and elig_clause_txt and elig_clause_txt[:40] not in answer_text:
            answer_text = f"{answer_text}\n\n[공고 참가자격 원문]\n{elig_clause_txt}"

        latency_ms = round((time.perf_counter() - t0) * 1000)
        trace_rec = self.record_trace(
            trigger=trigger,
            comp=comp,
            title=title,
            body=body,
            analysis=analysis,
            can_auto=can_auto,
            used_llm=used_llm,
            provider=llm_provider,
            model=llm_model,
            latency_ms=latency_ms,
            answer_text=answer_text,
            steps=steps,
            citations=citations,
            post_id=post_id,
            actual_staff_reply=actual_staff_reply,
            staff_reply_author=staff_reply_author,
            staff_reply_time=staff_reply_time,
            entailment=entailment_meta,
        )

        return {
            **analysis,
            "trace_id": trace_rec["trace_id"],
            "agent": {
                "provider": llm_provider,
                "model": llm_model,
                "used_llm": used_llm,
                "latency_ms": latency_ms,
                "can_auto_answer": can_auto,
                "answer_text": answer_text,
                "citations": citations,
                "steps": steps,
            },
        }

    async def run_host_audit_agent(
        self,
        hub: CompetitionHub,
        cid: str,
        meta: dict[str, Any] | None = None,
        sections: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Host Semantic Linter Agent: runs rule lint + optional deep LLM ambiguity audit."""
        comp = hub.get_competition(cid)
        if not comp:
            raise KeyError(f"Competition not found: {cid}")
        payload = {
            "meta": {**(comp.get("meta") or {}), **(meta or {})},
            "sections": {**(comp.get("sections") or {}), **(sections or {})},
        }
        t0 = time.perf_counter()
        lint = lint_announcement(payload)

        steps = [
            {
                "tool": "rule_linter",
                "title": "시스템 기준값 × 본문 수치 교차 검사",
                "status": "done",
                "detail": f"치명 충돌 {lint['error_count']}건, 빈출 질문 예방 후보 {lint['warning_count']}건 감지 (점수 {lint['score']}점)",
            }
        ]

        ai_findings: list[dict[str, Any]] = []
        sec_excerpt = "\n\n".join(
            f"[{k}]\n{str(payload['sections'].get(k) or '')[:700]}"
            for k in ("rules", "evaluationCriteria", "dataDescription", "schedule")
            if payload["sections"].get(k)
        )
        sys_prompt = (
            "당신은 대회 공고 검수 AI 에이전트입니다.\n"
            "운영진이 공고를 올리기 전에 참가자가 헷갈려 Q&A를 올릴 법한 애매한 표현이나 섹션 간 잠재 충돌 2가지를 찾아주세요.\n"
            "반드시 아래 JSON 배열 형식으로만 응답하세요 (다른 말 금지):\n"
            '[{"title":"짧은 이슈 제목","predicted_q":"예상되는 참가자 질문","section_key":"rules|evaluationCriteria|dataDescription|schedule","detail":"왜 문제가 되는지 한 문장","patch_addition":"• [추가 안내] 공고에 바로 덧붙일 명확한 한 문장"}]'
        )
        user_prompt = (
            f"대회명: {comp['title']}\n"
            f"시스템 설정: 최대팀원={payload['meta'].get('maxTeamSize')}, 일일제출={payload['meta'].get('maxSubmitPerDay')}, 종료일={payload['meta'].get('endDate')}\n\n"
            f"=== 공고 주요 본문 ===\n{sec_excerpt[:2400]}"
        )
        gen = await self._generate(sys_prompt, user_prompt, max_tokens=480)
        if gen["ok"]:
            parsed = _extract_json_list(gen["text"])
            for idx, item in enumerate(parsed[:3]):
                sec_key = str(item.get("section_key") or "rules")
                if sec_key not in {"rules", "evaluationCriteria", "dataDescription", "schedule", "agreement", "description"}:
                    sec_key = "rules"
                addition = str(item.get("patch_addition") or "").strip()
                cur_sec_text = str(payload["sections"].get(sec_key) or "")
                ai_findings.append(
                    {
                        "id": f"ai_audit_{idx}",
                        "title": str(item.get("title") or "AI 감지 모호성"),
                        "predicted_q": str(item.get("predicted_q") or ""),
                        "section_key": sec_key,
                        "detail": str(item.get("detail") or ""),
                        "patch_addition": addition,
                        "fix": {
                            "label": f"[{sec_key}]에 AI 제안 문구 반영",
                            "section_patch": {sec_key: (cur_sec_text + "\n" + addition).strip()} if addition else {},
                        }
                        if addition
                        else None,
                    }
                )
            steps.append(
                {
                    "tool": "semantic_audit",
                    "title": f"AI 심층 문맥 감사 완료 ({gen['provider']} · {gen['model']})",
                    "status": "done",
                    "detail": f"규칙 엔진 외 잠재 질의/모호성 {len(ai_findings)}건 추가 발굴 ({gen['latency_ms']}ms)",
                }
            )
        else:
            steps.append(
                {
                    "tool": "semantic_audit_fallback",
                    "title": "규칙 · 빈출 패턴 기반 진단 완료",
                    "status": "done",
                    "detail": f"1,445건 실측 빈출 Q&A 가드 {len(lint.get('predicted_questions') or [])}건 매칭 ({gen.get('error')})",
                }
            )

        return {
            "lint": lint,
            "ai_findings": ai_findings,
            "provider": gen["provider"],
            "model": gen["model"],
            "used_llm": bool(ai_findings),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "steps": steps,
        }

    async def run_host_triage_assist(
        self,
        hub: CompetitionHub,
        cid: str,
        post_id: str,
    ) -> dict[str, Any]:
        """Generate natural host reply draft + storage recommendation for one Q&A post."""
        comp = hub.get_competition(cid)
        if not comp:
            raise KeyError(f"Competition not found: {cid}")
        post = next((p for p in comp["posts"] if p["id"] == post_id), None)
        if not post:
            raise KeyError(f"Post not found: {post_id}")

        analysis = hub.analyze_question(cid, post["title"], post.get("body", ""), post.get("slots"))
        ev_chunks: list[str] = []
        for a in (analysis.get("ann_hits") or [])[:3]:
            ev_chunks.append(f"[공고 {a['section']}]\n{a['text'][:400]}")
        for h in (analysis.get("intra_hits") or [])[:2]:
            ev_chunks.append(f"[기존 답변 참고: {h['title']}]\n{h['answer'][:300]}")
        for c in (analysis.get("cross_hits") or [])[:1]:
            ev_chunks.append(f"[타 대회 선례 참고용: {c['comp_title']}]\nQ: {c['title']}\nA: {c['answer'][:260]}")
        dctx = analysis.get("domain_context") or {}
        for er in (dctx.get("explicit_rules") or [])[:2]:
            ev_chunks.append(f"[Context DB 명시규칙({er['concept_id']} | {er['source_section']})]\n{er['excerpt']}")
        for rg in (dctx.get("rule_gaps") or [])[:2]:
            ev_chunks.append(f"[공고 누락 경보({rg['concept_id']})]\n{rg['reason']}")
        for tk in (dctx.get("tacit_hints") or [])[:2]:
            caution = " (단일 대회 사례 — 본 대회 적용 여부 운영진 확인 필수)" if tk.get("competition_count", 1) < 2 or tk.get("authority") == "needs_host_confirmation_per_comp" else ""
            ev_chunks.append(f"[과거 대회 암묵지 참고({tk['id']}{caution})]\n{tk['rule_statement']}")
        replies_txt = "\n".join(
            f"- [{r.get('badge') or '댓글'}] {r.get('author')}: {str(r.get('text') or '')[:220]}"
            for r in (post.get("replies") or [])[:3]
        )

        sys_prompt = (
            "당신은 데이콘(DACON) 대회 운영진을 보조하는 운영 AI 에이전트입니다.\n"
            "질문 원문, 기존 댓글, 공고·기답변·Context DB 근거를 읽고 아래 JSON 형식으로만 답하세요.\n"
            "규칙:\n"
            "1. 'draft_reply': 반드시 '안녕하세요, 데이콘입니다.'로 시작하며, 참가자가 질문 본문에서 실제로 물은 핵심 사항(예: 자퇴·중퇴자 가능 여부, 팀 병합 제출 횟수 등)에 직접 답하는 정중한 한국어 초안(3~5문장)을 작성하세요. [기존 답변 참고]에 나온 다른 사람의 닉네임이나 다른 연도/사례(예: '2023년 2월 졸업자')를 무작정 복사하지 말고 현재 질문에 맞게 답하세요. '[여기에 입력]' 같은 빈 괄호는 절대 쓰지 마세요. 공고에 명시되지 않은 경계·예외 기준(예: 자퇴 후 3년 이내 미취업자 포함 여부)은 AI가 임의로 '해당 안 되는 것으로 보입니다'라고 불가 단정하지 말고, 먼저 실무적으로 가능한 방향 또는 조건부 확인 문구(예: 자퇴·재학/미취업 예외 조건 포함 가능 여부 안내)로 초안을 작성한 뒤 끝에 '(※ 운영진 최종 정책 확정 후 허용/제외 기준 확인)'처럼 검수 안내를 1줄 붙이세요.\n"
            "2. 'patch_section': 공고에 규칙을 추가할 경우 가장 적절한 섹션 키 하나만 선택 ('description' | 'rules' | 'evaluationCriteria' | 'schedule' | 'dataDescription').\n"
            "3. 'patch_addition': 공고 원문에 자연스럽게 이어 붙일 1줄 규칙 문장('- '로 시작, '[Q&A 반영]' 말머리 및 특정 질문자 사례 복사 금지). D1 개별 계정/오류 조치면 빈 문자열(\"\")을 반환하세요.\n"
            "4. 'storage_reason': 왜 공고 추가+FAQ / FAQ만 / 개별처리인지 1문장 이유.\n"
            '출력 JSON: {"draft_reply": "...", "patch_section": "rules", "patch_addition": "- ...", "storage_reason": "..."}'
        )
        user_prompt = (
            f"대회명: {comp.get('title')}\n"
            f"질문 제목: {post['title']}\n"
            f"질문 본문: {post.get('body') or '(본문 없음)'}\n"
            + (f"기존 댓글:\n{replies_txt}\n" if replies_txt else "")
            + f"AI 1차 분류: {analysis['route_label']}\n저장 기준: {analysis['storage_policy']['label']}\n\n"
            + ("\n\n".join(ev_chunks) if ev_chunks else "직접 일치하는 공고 근거 없음")
        )
        gen = await self._generate(sys_prompt, user_prompt, max_tokens=560)
        if gen["ok"]:
            parsed = _extract_json_dict(gen["text"])
            ai_draft = str(parsed.get("draft_reply") or "").strip()
            if not ai_draft and not parsed:
                ai_draft = gen["text"].strip()
            if ai_draft and "[여기에" not in ai_draft:
                analysis["draft_reply"] = ai_draft
            valid_secs = {"description", "rules", "evaluationCriteria", "schedule", "dataDescription"}
            ai_sec = str(parsed.get("patch_section") or "").strip()
            ai_add = re.sub(r"^•?\s*\[Q&A\s*반영\]\s*", "- ", str(parsed.get("patch_addition") or "").strip())
            if ai_add and analysis.get("route") != "D1_운영진직접개입":
                cur_ps = analysis.get("patch_suggestion") or {}
                sec_key = ai_sec if ai_sec in valid_secs else cur_ps.get("section_key", "rules")
                analysis["patch_suggestion"] = {
                    "section_key": sec_key,
                    "old_preview": str(comp["sections"].get(sec_key) or "")[:180],
                    "addition": ai_add,
                }
            ai_reason = str(parsed.get("storage_reason") or "").strip()
            if ai_reason:
                analysis["storage_policy"]["reason"] = ai_reason
            analysis["ai_draft_meta"] = {"used_llm": True, "provider": gen["provider"], "model": gen["model"], "latency_ms": gen["latency_ms"]}
        else:
            analysis["ai_draft_meta"] = {"used_llm": False, "provider": "grounded", "model": "deterministic-rag", "latency_ms": 0}

        hub.attach_ai_triage_result(cid, post_id, analysis, auto_post_if_eligible=False)
        meta = analysis.get("ai_draft_meta") or {}
        staff_rep = next((r for r in (post.get("replies") or []) if r.get("is_staff") and str(r.get("text") or "").strip()), None)
        staff_actual = str(staff_rep.get("text") or "").strip() if staff_rep else ""
        self.record_trace(
            trigger="triage_assist",
            comp=comp,
            title=post["title"],
            body=post.get("body", ""),
            analysis=analysis,
            can_auto=bool(analysis.get("ai_answer_eligible")),
            used_llm=bool(meta.get("used_llm")),
            provider=str(meta.get("provider") or "grounded"),
            model=str(meta.get("model") or "deterministic-rag"),
            latency_ms=int(meta.get("latency_ms") or 0),
            answer_text=analysis.get("draft_reply") or "",
            steps=[
                {"tool": "rag_search", "title": "공고·기답변·Context DB 조회", "status": "done", "detail": f"검색모드: {analysis.get('retrieval_mode', 'lexical_tfidf')}"},
                {"tool": "triage_copilot", "title": "운영진 답변 초안 & 패치 생성", "status": "done", "detail": f"{meta.get('provider', 'grounded')} · {meta.get('model', 'deterministic-rag')}"},
            ],
            citations=[],
            post_id=post_id,
            actual_staff_reply=staff_actual or None,
            staff_reply_author=str(staff_rep.get("author") or "") if staff_rep else None,
            staff_reply_time=str(staff_rep.get("time") or "") if staff_rep else None,
        )
        return analysis

    async def run_host_batch_triage(
        self,
        hub: CompetitionHub,
        cid: str,
        auto_answer_ab: bool = True,
        max_items: int = 8,
    ) -> dict[str, Any]:
        """Batch-process waiting Q&As: auto-answer grounded A/B items and prepare drafts/policies for human items."""
        comp = hub.get_competition(cid)
        if not comp:
            raise KeyError(f"Competition not found: {cid}")

        t0 = time.perf_counter()
        pending = [
            p for p in comp["posts"]
            if p.get("bucket") == "qa" and p.get("status") not in ("answered", "ai_answered")
        ][:max_items]

        auto_answered_ids: list[str] = []
        drafted_ids: list[str] = []
        breakdown: dict[str, int] = {"auto_ab": 0, "d1_none": 0, "d2a_faq": 0, "d2b_c_ann_faq": 0}

        for p in pending:
            staff_rep = next((r for r in (p.get("replies") or []) if r.get("is_staff") and str(r.get("text") or "").strip()), None)
            if auto_answer_ab:
                res = await self.run_participant_agent(
                    hub,
                    cid,
                    p["title"],
                    p.get("body", ""),
                    p.get("slots"),
                    allow_llm=True,
                    trigger="triage_batch",
                    post_id=str(p["id"]),
                    actual_staff_reply=str(staff_rep.get("text") or "").strip() if staff_rep else None,
                    staff_reply_author=str(staff_rep.get("author") or "") if staff_rep else None,
                    staff_reply_time=str(staff_rep.get("time") or "") if staff_rep else None,
                    exclude_post_id=str(p["id"]),
                )
                target = res["storage_policy"]["target"]
                if res["ai_answer_eligible"]:
                    out = hub.attach_ai_triage_result(
                        cid,
                        p["id"],
                        res,
                        ai_reply_text=res["agent"]["answer_text"],
                        auto_post_if_eligible=True,
                    )
                    if out["auto_answered"]:
                        auto_answered_ids.append(p["id"])
                        breakdown["auto_ab"] += 1
                    continue
            else:
                res = hub.analyze_question(cid, p["title"], p.get("body", ""), p.get("slots"))
                target = res["storage_policy"]["target"]

            # Prepare copilot draft for human-needed items (limit expensive LLM drafts cleanly)
            if len(drafted_ids) < 3:
                await self.run_host_triage_assist(hub, cid, p["id"])
            else:
                hub.attach_ai_triage_result(cid, p["id"], res, auto_post_if_eligible=False)
            drafted_ids.append(p["id"])
            if target == "none":
                breakdown["d1_none"] += 1
            elif target == "faq":
                breakdown["d2a_faq"] += 1
            else:
                breakdown["d2b_c_ann_faq"] += 1

        return {
            "processed_count": len(pending),
            "auto_answered_count": len(auto_answered_ids),
            "drafted_count": len(drafted_ids),
            "auto_answered_ids": auto_answered_ids,
            "drafted_ids": drafted_ids,
            "breakdown": breakdown,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "competition": hub.get_competition(cid),
        }


def _extract_json_dict(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.I | re.S)
    match = re.search(r"\{.*\}", cleaned, re.S)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _parse_entailment(text: str) -> tuple[bool, str] | None:
    """Parse {"entailed": bool, "reason": str}.

    Fail-closed: a truncated/malformed reply is only accepted when it says `false` (veto);
    a partial `true` is never trusted and returns None (→ retry / safe block).
    """
    data = _extract_json_dict(text)
    if isinstance(data.get("entailed"), bool):
        return data["entailed"], str(data.get("reason") or "").strip()
    m = re.search(r'"entailed"\s*:\s*"?(true|false)', text or "", re.I)
    if not m or m.group(1).lower() != "false":
        return None
    r = re.search(r'"reason"\s*:\s*"([^"]*)', text or "")
    return False, (r.group(1).strip() if r else "")


def _extract_json_list(text: str) -> list[dict[str, Any]]:
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
        return [x for x in data if isinstance(x, dict)]
    except Exception:
        return []
