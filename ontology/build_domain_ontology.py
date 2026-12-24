"""Data-driven Domain Context Ontology (Context DB) Builder for Dacon/Daker Q&A Agent.

Extracts structured knowledge from unstructured competition announcements, Q&A logs,
staff replies, and human corrections/post-launch edits:
  1. Entities        (Competition, DomainConcept, CompType)
  2. Relations       (has_type, specifies_rule, missing_rule, conflicts_with,
                      implies_concept, excludes_rule, reveals_tacit, supersedes)
  3. ExplicitRules   (Competition-scoped rules grounded in meta + 7 announcement sections)
  4. TacitKnowledge  (Cross-competition operational rules mined from 390 staff replies)
  5. HumanCorrections(Post-launch announcement edits, staff apologies/corrections, lint conflicts)

Output: ontology/domain_context_ontology.json
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from qa_engine import CompetitionHub, lint_announcement

OUTPUT_PATH = Path(__file__).resolve().parent / "domain_context_ontology.json"

# 1. Domain Concept Taxonomy (18 atomic concepts mined from 495 Q&As & 321 announcements)
CONCEPT_DEFS: list[dict[str, Any]] = [
    {
        "id": "CON-TEAM-SIZE",
        "category": "Team/Eligibility",
        "name": "팀 최대 인원 및 구성",
        "query_pat": r"팀\s*(?:최대\s*)?(?:인원|명수|구성)|몇\s*명|개인\s*참가",
        "rule_pat": r"팀\s*최대\s*인원|최대\s*\d+\s*(?:명|인)|개인\s*또는\s*팀",
        "meta_field": "maxTeamSize",
        "default_gap_route": "A_B_공고기반_기답변",
        "default_storage": "none",
    },
    {
        "id": "CON-TEAM-MERGE",
        "category": "Team/Eligibility",
        "name": "팀 병합·잠금·제출횟수 합산",
        "query_pat": r"팀\s*병합|팀\s*잠금|팀원\s*(?:합류|누락|추가|변경)",
        "rule_pat": r"팀\s*병합.{0,40}(?:제출\s*횟수|합산|마감|불가|가능)",
        "meta_field": "mergeDeadline",
        "default_gap_route": "D2b_공고누락_보편규칙",
        "default_storage": "announcement_and_faq",
    },
    {
        "id": "CON-ELIGIBILITY",
        "category": "Team/Eligibility",
        "name": "참가 자격·재학·졸업·예외 신분",
        "query_pat": r"참가\s*자격|자격\s*조건|재학생|졸업|미취업|휴학생|외국인|미성년",
        "rule_pat": r"참가\s*자격|참가\s*대상|누구나\s*참여|대한민국\s*국민|재학생|대학\(원\)생",
        "meta_field": None,
        "default_gap_route": "D2b_공고누락_보편규칙",
        "default_storage": "announcement_and_faq",
    },
    {
        "id": "CON-DAILY-SUBMIT",
        "category": "Submission/Format",
        "name": "1일 최대 제출 횟수 및 마감 일정",
        "query_pat": r"1일\s*(?:최대\s*)?제출|일일\s*제출|제출\s*횟수|제출\s*마감|마감일",
        "rule_pat": r"1일\s*(?:최대\s*)?제출|일일\s*(?:최대\s*)?제출|제출\s*마감|대회\s*종료",
        "meta_field": "maxSubmitPerDay",
        "default_gap_route": "A_B_공고기반_기답변",
        "default_storage": "none",
    },
    {
        "id": "CON-PDF-PAGE-SCOPE",
        "category": "Submission/Format",
        "name": "기획서/보고서 분량 계산(표지·목차·부록)",
        "query_pat": r"(?:기획서|보고서|pdf|hwp).{0,30}(?:분량|페이지|장\s*이내|표지|부록|목차|summary)|(?:표지|부록|페이지).{0,25}(?:포함|제외|제한)",
        "rule_pat": r"(?:표지|목차|부록|summary).{0,30}(?:제외|포함)",
        "meta_field": None,
        "applies_to_pat": r"기획서|보고서|PDF|HWP|페이지|장\s*이내",
        "default_gap_route": "D2b_공고누락_보편규칙",
        "default_storage": "announcement_and_faq",
    },
    {
        "id": "CON-DOC-FORMAT-FLEX",
        "category": "Submission/Format",
        "name": "기획서/보고서 양식·목차 수정 허용 기준",
        "query_pat": r"(?:기획서|보고서|문서)\s*양식|양식\s*(?:변경|수정|자유|별도)|목차.*변경|hwp.*(?:pdf|word)",
        "rule_pat": r"양식.{0,35}(?:변경|수정|자유|유지|준수).{0,25}(?:가능|불가|필수)",
        "meta_field": None,
        "applies_to_pat": r"기획서|보고서|양식|HWP|PDF",
        "default_gap_route": "D2b_공고누락_보편규칙",
        "default_storage": "announcement_and_faq",
    },
    {
        "id": "CON-DEMO-HOSTING",
        "category": "Submission/Format",
        "name": "데모 URL·호스팅·설치형·제출 교체",
        "query_pat": r"데모\s*(?:url|링크|영상)|호스팅|웹\s*서비스\s*유지|설치형|제출.*교체|수정본\s*교체",
        "rule_pat": r"(?:데모|url|호스팅|배포).{0,35}(?:유지|제출|접속|필수)",
        "meta_field": None,
        "default_gap_route": "D2a_유권해석_상황안내",
        "default_storage": "faq",
    },
    {
        "id": "CON-CODE-REPRO",
        "category": "Data/Model",
        "name": "2차 코드 검증·사전학습 가중치(weight) 재현 범위",
        "query_pat": r"코드\s*검증|재현|사전\s*학습|pretrained|\bweights?\b|가중치|oof|inference\s*재현",
        "rule_pat": r"(?:재현|코드\s*검증).{0,45}(?:학습|가중치|weight|추론|전체\s*코드)",
        "meta_field": None,
        "applies_to_pat": r"코드\s*제출|코드\s*검증|2차\s*평가|Private",
        "default_gap_route": "D2b_공고누락_보편규칙",
        "default_storage": "announcement_and_faq",
    },
    {
        "id": "CON-TEST-LEAKAGE",
        "category": "Data/Model",
        "name": "Test 데이터 학습·누수 금지 (Adversarial Weighting 등)",
        "query_pat": r"test\s*데이터.*(?:학습|사용|통계)|data\s*leakage|adversarial\s*weighting|pseudo\s*label",
        "rule_pat": r"(?:test|평가)\s*데이터.{0,40}(?:학습|사용|활용).{0,20}(?:불가|금지|제한)|data\s*leakage",
        "meta_field": None,
        "default_gap_route": "A_B_공고기반_기답변",
        "default_storage": "none",
    },
    {
        "id": "CON-EXTERNAL-DATA",
        "category": "Data/Model",
        "name": "외부 데이터·AI Hub·라이선스 허용 여부",
        "query_pat": r"외부\s*데이터|ai\s*hub|내국인\s*한정|크롤링|공개\s*데이터|라이선스",
        "rule_pat": r"외부\s*데이터.{0,40}(?:허용|가능|불가|금지|제한)",
        "meta_field": None,
        "default_gap_route": "D2a_유권해석_상황안내",
        "default_storage": "faq",
    },
    {
        "id": "CON-SYNTHETIC-LLM",
        "category": "Data/Model",
        "name": "LLM 데이터 증강·가상/합성 데이터·상용 API",
        "query_pat": r"llm\s*데이터\s*증강|데이터\s*증강|가상\s*데이터|합성\s*데이터|생성형\s*ai|상용\s*api|\bmlx\b",
        "rule_pat": r"(?:데이터\s*증강|가상\s*데이터|합성\s*데이터|생성형\s*ai|llm).{0,35}(?:허용|가능|불가|제한|명시)",
        "meta_field": None,
        "default_gap_route": "D2a_유권해석_상황안내",
        "default_storage": "faq",
    },
    {
        "id": "CON-PRIVATE-UNSELECTED",
        "category": "Evaluation/Scoring",
        "name": "최종 선택 외 제출물 Private 점수 공개·연습대회",
        "query_pat": r"(?:최종\s*선택\s*외|미선택).{0,25}private|private\s*점수\s*확인|연습\s*대회",
        "rule_pat": r"(?:최종\s*선택\s*외|미선택|연습\s*대회).{0,35}(?:private|비공개|확인\s*불가|제공되지\s*않)",
        "meta_field": None,
        "applies_to_pat": r"Private|Public|최종\s*제출|리더보드",
        "default_gap_route": "D2b_공고누락_보편규칙",
        "default_storage": "announcement_and_faq",
    },
    {
        "id": "CON-EVAL-METRIC",
        "category": "Evaluation/Scoring",
        "name": "Public/Private 평가 비율·데이터셋 개수·산식",
        "query_pat": r"public\s*(?:비율|평가|점수)|평가\s*(?:데이터셋|비율|산식|기준|방식)|데이터셋\s*갯?수",
        "rule_pat": r"public.{0,20}\d+\s*%|평가\s*산식|평가\s*기준|테스트\s*데이터",
        "meta_field": "evaluationStandard",
        "default_gap_route": "A_B_공고기반_기답변",
        "default_storage": "none",
    },
    {
        "id": "CON-ELO-BLIND",
        "category": "Evaluation/Scoring",
        "name": "ELO 상호평가·최소 투표·블라인드(팀명 비노출)",
        "query_pat": r"\belo\b|상호\s*평가|최소\s*투표|블라인드|팀명\s*노출",
        "rule_pat": r"(?:elo|상호\s*평가|블라인드).{0,40}(?:투표|노출|금지|필수|반영)",
        "meta_field": None,
        "default_gap_route": "D2b_공고누락_보편규칙",
        "default_storage": "announcement_and_faq",
    },
    {
        "id": "CON-IP-PORTFOLIO",
        "category": "Rights/IP",
        "name": "저작권·지식재산권·포트폴리오/GitHub 공개 범위",
        "query_pat": r"저작권|지식재산|귀속|비독점|포트폴리오|공개\s*범위|github|깃허브",
        "rule_pat": r"(?:저작권|지식재산|결과물|포트폴리오|github).{0,40}(?:귀속|소속|허락|공개|불가|가능)",
        "meta_field": None,
        "default_gap_route": "D2a_유권해석_상황안내",
        "default_storage": "faq",
    },
    {
        "id": "CON-CERT-PRIZE",
        "category": "Team/Eligibility",
        "name": "수료증·참가확인서·상금·동시수상",
        "query_pat": r"수료증|참가\s*확인서|인증서|상금|원천징수|동시\s*(?:참여|수상)",
        "rule_pat": r"(?:수료증|참가\s*확인서|인증서|상금|시상).{0,35}(?:발급|지급|마이페이지|불가|가능)",
        "meta_field": None,
        "default_gap_route": "D2a_유권해석_상황안내",
        "default_storage": "faq",
    },
    {
        "id": "CON-OPS-ERROR",
        "category": "Ops/Support",
        "name": "채점 오류·업로드 장애·임시저장 전환·인증번호/메일",
        "query_pat": r"오류|에러|error|업로드.*(?:실패|안)|채점.*(?:멈춤|대기|지연)|임시저장|제출\s*취소|재제출|인증번호|메일.*(?:발급|재안내|수신)",
        "rule_pat": r"dacon@dacon\.io|문의\s*메일",
        "meta_field": None,
        "default_gap_route": "D1_운영진직접개입",
        "default_storage": "none",
    },
    {
        "id": "CON-RULE-CONFLICT",
        "category": "Ops/Support",
        "name": "공고·UI·공통규정 상충 및 자료 누락 제보",
        "query_pat": r"모순|상충|불일치|공통\s*규정|규약.*적용|탈락한거\s*맞|누락|오타|잘못\s*기재",
        "rule_pat": r"$^",
        "meta_field": None,
        "default_gap_route": "C_공고모순_누락",
        "default_storage": "announcement_and_faq",
    },
    {
        "id": "CON-RUNTIME-ENV",
        "category": "Ops/Support",
        "name": "채점 환경·GPU·패키지·Docker·센터 PC·반출",
        "query_pat": r"채점\s*환경|채첨\s*환경|평가\s*환경|실행\s*환경|패키지|docker|도커|gpu|vram|런타임|센터\s*pc|반출|폐쇄망",
        "rule_pat": r"채점\s*환경|실행\s*환경|gpu|docker|패키지|반출|센터\s*pc",
        "meta_field": None,
        "default_gap_route": "D2a_유권해석_상황안내",
        "default_storage": "faq",
    },
    {
        "id": "CON-STAGE-FINALS",
        "category": "Evaluation/Scoring",
        "name": "예선·본선·2차 평가·발표평가·최종 선택 기한",
        "query_pat": r"본선|예선|2차\s*평가|발표\s*평가|stage\s*\d|최종\s*제출물\s*선택|제출\s*기한|시연\s*영상|일정",
        "rule_pat": r"본선|예선|2차\s*평가|발표\s*평가|최종\s*(?:제출물\s*)?선택",
        "meta_field": "numFinalSub",
        "default_gap_route": "A_B_공고기반_기답변",
        "default_storage": "none",
    },
    {
        "id": "CON-DATA-SCHEMA",
        "category": "Data/Model",
        "name": "제공 데이터 스키마·컬럼·라벨·사용 범위·CSV",
        "query_pat": r"데이터\s*(?:사용\s*범위|구성|셋|설명|형식|오류)|컬럼|라벨|csv|train|test|결측|변수|v\d+",
        "rule_pat": r"데이터\s*(?:설명|구성|형식|사용)|train|test|csv",
        "meta_field": None,
        "default_gap_route": "A_B_공고기반_기답변",
        "default_storage": "none",
    },
    {
        "id": "CON-AGENT-API",
        "category": "Data/Model",
        "name": "AI 에이전트·모델·외부 API·도구 활용 기준",
        "query_pat": r"\bapi\b|agent|에이전트|모델\s*(?:사용|크기|제한|선택)|프롬프트|파인튜닝|rag|mcp",
        "rule_pat": r"\bapi\b|에이전트|agent|모델\s*(?:제한|사용|허용)|llm",
        "meta_field": None,
        "default_gap_route": "D2a_유권해석_상황안내",
        "default_storage": "faq",
    },
    {
        "id": "CON-PROPOSAL-SUBMIT",
        "category": "Submission/Format",
        "name": "기획서·제안서·보고서·코드 제출 일반",
        "query_pat": r"기획서|제안서|보고서|ppt|발표\s*자료|코드\s*제출|추론\s*코드|파일\s*제출|제출\s*방법|제출\s*형식",
        "rule_pat": r"기획서|제안서|보고서|제출\s*형식|코드\s*제출",
        "meta_field": "submissionType",
        "default_gap_route": "A_B_공고기반_기답변",
        "default_storage": "none",
    },
]

# 2. Semantic Concept Implications & Competition-Type Exclusions (Reasoning Edges!)
SEMANTIC_RELATIONS: list[dict[str, str]] = [
    {
        "from": "adversarial_weighting",
        "rel": "implies_concept",
        "to": "CON-TEST-LEAKAGE",
        "rationale": "Adversarial weighting trains a classifier distinguishing train vs test features, directly touching test-data usage / leakage rules.",
    },
    {
        "from": "pseudo_labeling",
        "rel": "implies_concept",
        "to": "CON-TEST-LEAKAGE",
        "rationale": "Pseudo-labeling feeds test predictions into training; governed by test-data usage rules.",
    },
    {
        "from": "CON-SYNTHETIC-LLM",
        "rel": "implies_concept",
        "to": "CON-CODE-REPRO",
        "rationale": "LLM/synthetic augmentation requires submitting generation+training code during stage-2 verification.",
    },
    {
        "from": "CON-EXTERNAL-DATA",
        "rel": "implies_concept",
        "to": "CON-CODE-REPRO",
        "rationale": "Allowed external datasets must be documented and reproducible in stage-2 code review.",
    },
    {
        "from": "CompType:idea",
        "rel": "excludes_rule",
        "to": "algorithm_common_rule",
        "rationale": "Dacon algorithm-track common rules (e.g. R/Python-only, submission-gated team merge) do NOT apply to idea hackathons.",
    },
    {
        "from": "CompType:development",
        "rel": "excludes_rule",
        "to": "algorithm_r_python_only",
        "rationale": "Web/AI-Agent development hackathons allow JS/TS/React/etc., overriding legacy R/Python-only clauses.",
    },
]

# 3. Tacit Knowledge Patterns (mined across 390 real staff replies)
TACIT_KNOWLEDGE_DEFS: list[dict[str, Any]] = [
    {
        "id": "TK-01",
        "concept_id": "CON-CODE-REPRO",
        "title": "사전학습 가중치·증강 사용 시 전 과정 재현 코드 제출 원칙",
        "rule_statement": "사전학습 모델·가중치·LLM 증강을 활용하더라도 2차 코드 검증에서 최종 점수를 재현할 수 있는 전처리~학습~추론 전체 코드와 출처를 제출해야 한다.",
        "authority": "needs_host_confirmation_per_comp",
        "action_policy": "escalate_d2b_or_faq",
        "staff_pat": r"재현|전체\s*코드|학습.*추론|출처.*명시",
    },
    {
        "id": "TK-02",
        "concept_id": "CON-EXTERNAL-DATA",
        "title": "외부 데이터·AI Hub 허용의 3대 조건 (동등 접근·비영리/라이선스·출처)",
        "rule_statement": "모든 참가자가 동일한 절차로 접근 가능하고 라이선스상 대회 목적 학습이 허용되는 공개 데이터만 조건부 허용되며, 대회 종료 후 외부 유출/상업 이용은 금지된다.",
        "authority": "needs_host_confirmation_per_comp",
        "action_policy": "escalate_d2a_faq",
        "staff_pat": r"외부\s*데이터.{0,30}(?:불가|가능|허용|제한)|동일한.*절차|비영리|라이선스",
    },
    {
        "id": "TK-03",
        "concept_id": "CON-OPS-ERROR",
        "title": "개별 계정·발급·미수신·권한 사안의 dacon@dacon.io 이관 원칙",
        "rule_statement": "개별 메일 재발송, 계정 인증, 본선 자료 개별 전달, 본인 확인이 필요한 사안은 공개 게시판 대신 dacon@dacon.io로 이관 처리한다.",
        "authority": "universal_platform_default",
        "action_policy": "escalate_d1",
        "staff_pat": r"dacon@dacon\.io|메일로\s*(?:문의|안내|회신|발송|재안내)",
    },
    {
        "id": "TK-04",
        "concept_id": "CON-PRIVATE-UNSELECTED",
        "title": "최종 선택 외 제출물 Private 점수 비공개 원칙",
        "rule_statement": "최종 평가 제출물로 선택하지 않은 submission의 Private 점수는 대회 종료 후에도 별도 공개/확인할 수 없다.",
        "authority": "needs_host_confirmation_per_comp",
        "action_policy": "escalate_d2b_patch",
        "staff_pat": r"최종\s*선택.*외|미선택.*private|private.*확인.*(?:불가|어렵)",
    },
    {
        "id": "TK-05",
        "concept_id": "CON-CERT-PRIZE",
        "title": "참가확인서·수료증의 대회 종료 후 마이페이지 발급 원칙",
        "rule_statement": "유효 제출 및 평가를 완료한 참가자에 한해 대회 종료 후 마이페이지에서 참가확인서/수료증을 발급할 수 있다.",
        "authority": "universal_platform_default",
        "action_policy": "auto_if_in_announcement_else_faq",
        "staff_pat": r"마이페이지|대회\s*종료\s*후.{0,25}(?:발급|확인서|수료증)|참가\s*확인서.*발급",
    },
    {
        "id": "TK-06",
        "concept_id": "CON-PDF-PAGE-SCOPE",
        "title": "기획서/보고서 페이지 제한의 표지·목차·부록 산입 기준",
        "rule_statement": "페이지 제한 시 표지·부록 포함 여부(예: KIC는 2페이지 Summary부터 10장 이내)는 공고에 미기재 시 즉시 다중 중복 질의가 발생하므로 원공고에 반드시 명시해야 한다.",
        "authority": "needs_host_confirmation_per_comp",
        "action_policy": "escalate_d2b_patch",
        "staff_pat": r"표지.{0,20}(?:제외|포함)|부록.{0,20}(?:제외|포함)|2페이지.*summary",
    },
    {
        "id": "TK-07",
        "concept_id": "CON-RULE-CONFLICT",
        "title": "대회 유형별 공통규정 적용 배제 원칙 (알고리즘 ≠ 아이디어/웹개발)",
        "rule_statement": "데이콘 공통 약관의 알고리즘 대회 규정(R/Python 한정, 제출 후 팀 구성 등)은 아이디어·웹개발 해커톤에 자동 적용되지 않으며 충돌 시 공고 수정이 필요하다.",
        "authority": "universal_platform_default",
        "action_policy": "escalate_c_alert",
        "staff_pat": r"아이디어\s*대회|알고리즘.*대회.*적용|본\s*대회.*해당.*않",
    },
    {
        "id": "TK-08",
        "concept_id": "CON-OPS-ERROR",
        "title": "제출 완료 건 수정·임시저장 전환의 운영진 수동 조치 원칙",
        "rule_statement": "최종 제출 완료된 산출물의 수정/교체는 참가자가 직접 되돌릴 수 없으며 운영진이 수동으로 임시저장 상태로 전환해야 한다.",
        "authority": "universal_platform_default",
        "action_policy": "escalate_d1",
        "staff_pat": r"임시저장.*(?:변경|전환)|수정.*가능하도록",
    },
    {
        "id": "TK-09",
        "concept_id": "CON-TEST-LEAKAGE",
        "title": "Test 데이터 분포·피처의 학습 활용(Data Leakage) 금지 원칙",
        "rule_statement": "Test 데이터를 학습 또는 가중치 산출(Adversarial Weighting 등)에 직간접적으로 사용하는 행위는 Data Leakage 규정에 따라 엄격히 금지된다.",
        "authority": "universal_platform_default",
        "action_policy": "auto_if_rule_exists",
        "staff_pat": r"data\s*leakage|test\s*데이터.{0,30}(?:불가|금지|사용할\s*수\s*없)",
    },
    {
        "id": "TK-10",
        "concept_id": "CON-DOC-FORMAT-FLEX",
        "title": "보고서 양식의 필수 항목 유지 조건부 서식 변경 원칙",
        "rule_statement": "제공된 보고서 양식의 목차·순서·서식은 필수 평가 항목을 누락하지 않는 범위에서 조정 가능하다.",
        "authority": "needs_host_confirmation_per_comp",
        "action_policy": "escalate_d2b_patch",
        "staff_pat": r"양식.{0,25}(?:변경|수정|추가).*가능|필수.*항목",
    },
]

CORRECTION_PAT = re.compile(
    r"잘못\s*답변|혼선.*죄송|수정\s*예정|수정.*반영|공지.*수정|추가\s*안내.*반영|정정",
    re.I,
)


def infer_comp_type(comp: dict[str, Any]) -> str:
    title = (comp.get("title") or "").lower()
    sub = str((comp.get("meta") or {}).get("submissionType") or "").lower()
    desc = str((comp.get("sections") or {}).get("description") or "")[:600].lower()
    if any(k in title or k in desc for k in ("아이디어", "시각화", "기획", "idea", "새싹 해커톤")):
        return "idea"
    if comp.get("platform") == "daker" or any(
        k in title or k in desc for k in ("에이전트", "agent", "웹서비스", "mvp", "플랫폼", "앱", "서비스 개발")
    ):
        return "development"
    if "code" in sub or "csv" in desc or "f1" in desc or "rmse" in desc or "auc" in desc:
        return "algorithm"
    return "algorithm"


def infer_polarity(snippet: str) -> str:
    if re.search(r"불가|금지|안\s*됨|제공되지\s*않|제한", snippet):
        return "prohibited"
    if re.search(r"단,|다만|조건|한해|범위\s*내|제출해야|명시해야", snippet):
        return "conditional"
    if re.search(r"가능|허용", snippet):
        return "allowed"
    return "specified"


def extract_concepts_from_text(text: str) -> list[str]:
    """Extract matched DomainConcept IDs + semantic implications from free text."""
    hits: list[str] = []
    for cdef in CONCEPT_DEFS:
        if re.search(cdef["query_pat"], text, re.I):
            hits.append(cdef["id"])
    # Apply semantic implication rules (e.g. adversarial weighting -> CON-TEST-LEAKAGE)
    low = text.lower()
    if "adversarial" in low and "weight" in low and "CON-TEST-LEAKAGE" not in hits:
        hits.append("CON-TEST-LEAKAGE")
    if "pseudo" in low and "label" in low and "CON-TEST-LEAKAGE" not in hits:
        hits.append("CON-TEST-LEAKAGE")
    return hits


def build_domain_ontology(hub: CompetitionHub | None = None) -> dict[str, Any]:
    hub = hub or CompetitionHub()

    competitions_nodes: list[dict[str, Any]] = []
    explicit_rules: list[dict[str, Any]] = []
    rule_gaps: list[dict[str, Any]] = []
    human_corrections: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    comp_rule_map: dict[str, set[str]] = {}
    comp_gap_map: dict[str, set[str]] = {}

    # 1. Extract Competition Entities, Explicit Rules, Rule Gaps, and Post-launch Edits/Conflicts
    for cid in hub.ordered_ids:
        comp = hub.competitions[cid]
        ctype = infer_comp_type(comp)
        sections = comp.get("sections") or {}
        meta = comp.get("meta") or {}
        full_text = "\n".join(str(v or "") for v in sections.values())

        lint = lint_announcement({"meta": meta, "sections": sections})
        competitions_nodes.append(
            {
                "id": cid,
                "platform": comp["platform"],
                "title": comp["title"],
                "comp_type": ctype,
                "meta": {
                    "maxTeamSize": meta.get("maxTeamSize"),
                    "maxSubmitPerDay": meta.get("maxSubmitPerDay"),
                    "numFinalSub": meta.get("numFinalSub"),
                    "endDate": meta.get("endDate"),
                },
                "lint_error_count": lint["error_count"],
                "post_launch_edit_count": len(comp.get("post_launch_edits") or []),
            }
        )
        edges.append({"from": cid, "rel": "has_type", "to": f"CompType:{ctype}"})

        found_concepts: set[str] = set()
        gap_concepts: set[str] = set()

        for cdef in CONCEPT_DEFS:
            con_id = cdef["id"]
            if con_id == "CON-RULE-CONFLICT":
                continue
            matched_sec = None
            matched_snip = ""
            # Check structured meta first
            mfield = cdef.get("meta_field")
            if mfield and meta.get(mfield) not in (None, "", 0):
                matched_sec = f"meta.{mfield}"
                matched_snip = f"{mfield}={meta.get(mfield)}"
            # Check announcement sections
            rx = re.compile(cdef["rule_pat"], re.I)
            for skey, stext in sections.items():
                m = rx.search(str(stext or ""))
                if m:
                    matched_sec = skey
                    start = max(0, m.start() - 40)
                    end = min(len(str(stext)), m.end() + 90)
                    matched_snip = str(stext)[start:end].replace("\n", " ").strip()
                    break

            if matched_sec:
                found_concepts.add(con_id)
                rule_id = f"RULE:{cid}:{con_id}"
                explicit_rules.append(
                    {
                        "id": rule_id,
                        "comp_id": cid,
                        "concept_id": con_id,
                        "source_section": matched_sec,
                        "polarity": infer_polarity(matched_snip),
                        "excerpt": matched_snip[:180],
                    }
                )
                edges.append({"from": cid, "rel": "specifies_rule", "to": rule_id})
            else:
                applies_pat = cdef.get("applies_to_pat")
                if applies_pat and re.search(applies_pat, full_text, re.I):
                    gap_concepts.add(con_id)
                    rule_gaps.append(
                        {
                            "comp_id": cid,
                            "concept_id": con_id,
                            "reason": f"공고에 '{cdef['name']}' 관련 키워드는 등장하나 명확한 기준 문장이 누락됨",
                        }
                    )
                    edges.append({"from": cid, "rel": "missing_rule", "to": con_id})

        comp_rule_map[cid] = found_concepts
        comp_gap_map[cid] = gap_concepts

        # Record lint conflicts as structured HumanCorrection / Conflict items
        for issue in lint["issues"]:
            if issue["severity"] == "error":
                corr_id = f"CONFLICT:{cid}:{issue['id']}"
                human_corrections.append(
                    {
                        "id": corr_id,
                        "kind": "announcement_conflict",
                        "comp_id": cid,
                        "title": issue["title"],
                        "detail": issue["detail"],
                    }
                )
                edges.append({"from": cid, "rel": "conflicts_with", "to": corr_id})

        # Record post-launch edits (`m_times`)
        for ed in comp.get("post_launch_edits") or []:
            human_corrections.append(
                {
                    "id": f"EDIT:{cid}:{ed['field']}:{ed['time'][:10]}",
                    "kind": "post_launch_edit",
                    "comp_id": cid,
                    "field": ed["field"],
                    "time": ed["time"],
                }
            )

    # 2. Mine Tacit Knowledge & Staff Corrections from 495 Pure Q&A Logs
    qa_total = 0
    qa_with_concept = 0
    staff_answered = 0
    concept_qa_freq: Counter = Counter()
    tacit_instances: list[dict[str, Any]] = []

    tk_matches: dict[str, list[dict[str, Any]]] = {tk["id"]: [] for tk in TACIT_KNOWLEDGE_DEFS}

    for cid in hub.ordered_ids:
        comp = hub.competitions[cid]
        for p in comp["posts"]:
            if p.get("bucket") != "qa":
                continue
            qa_total += 1
            q_txt = f"{p['title']}\n{p.get('body', '')}"
            concepts = extract_concepts_from_text(q_txt)
            if concepts:
                qa_with_concept += 1
                for c in concepts:
                    concept_qa_freq[c] += 1

            staff_reps = [r for r in p.get("replies") or [] if r.get("is_staff")]
            if not staff_reps:
                continue
            staff_answered += 1
            rep_text = "\n".join(r["text"] for r in staff_reps)

            for tk in TACIT_KNOWLEDGE_DEFS:
                if re.search(tk["staff_pat"], rep_text, re.I):
                    tk_matches[tk["id"]].append(
                        {
                            "comp_id": cid,
                            "post_id": p["id"],
                            "q_title": p["title"][:90],
                            "reply_excerpt": rep_text[:180].replace("\n", " "),
                        }
                    )

            if CORRECTION_PAT.search(rep_text):
                corr_id = f"STAFF_CORR:{cid}:{p['id']}"
                human_corrections.append(
                    {
                        "id": corr_id,
                        "kind": "staff_correction_or_apology",
                        "comp_id": cid,
                        "post_id": p["id"],
                        "q_title": p["title"][:90],
                        "reply_excerpt": rep_text[:200].replace("\n", " "),
                    }
                )
                edges.append({"from": corr_id, "rel": "supersedes", "to": cid})

    for tk in TACIT_KNOWLEDGE_DEFS:
        hits = tk_matches[tk["id"]]
        comps_covered = sorted({h["comp_id"] for h in hits})
        tacit_instances.append(
            {
                "id": tk["id"],
                "concept_id": tk["concept_id"],
                "title": tk["title"],
                "rule_statement": tk["rule_statement"],
                "authority": tk["authority"],
                "action_policy": tk["action_policy"],
                "evidence_count": len(hits),
                "competition_count": len(comps_covered),
                "sample_evidence": hits[:3],
            }
        )
        edges.append({"from": tk["id"], "rel": "reveals_tacit", "to": tk["concept_id"]})

    # 3. Extraction Quality Metrics (Bullet 4 of user's image!)
    multi_comp_tk = sum(1 for t in tacit_instances if t["competition_count"] >= 2)
    quality_metrics = {
        "competitions_analyzed": len(competitions_nodes),
        "pure_qa_analyzed": qa_total,
        "staff_answered_analyzed": staff_answered,
        "qa_concept_coverage_pct": round(100.0 * qa_with_concept / max(1, qa_total), 1),
        "explicit_rules_extracted": len(explicit_rules),
        "avg_explicit_rules_per_comp": round(len(explicit_rules) / max(1, len(competitions_nodes)), 2),
        "rule_gaps_detected": len(rule_gaps),
        "tacit_knowledge_rules": len(tacit_instances),
        "tacit_cross_comp_generalizable_pct": round(
            100.0 * multi_comp_tk / max(1, len(tacit_instances)), 1
        ),
        "human_corrections_captured": {
            "total": len(human_corrections),
            "announcement_conflicts": sum(1 for c in human_corrections if c["kind"] == "announcement_conflict"),
            "post_launch_edits": sum(1 for c in human_corrections if c["kind"] == "post_launch_edit"),
            "staff_corrections": sum(1 for c in human_corrections if c["kind"] == "staff_correction_or_apology"),
        },
        "top_concepts_by_qa_volume": [
            {"concept_id": cid, "qa_count": cnt} for cid, cnt in concept_qa_freq.most_common(10)
        ],
    }

    payload = {
        "schema_version": "1.0.0",
        "ontology_name": "Dacon-Daker-Domain-Context-Ontology",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "schema": {
            "entity_types": ["Competition", "CompType", "DomainConcept"],
            "knowledge_types": ["ExplicitRule", "RuleGap", "TacitKnowledge", "HumanCorrection"],
            "relation_types": [
                "has_type",
                "specifies_rule",
                "missing_rule",
                "conflicts_with",
                "implies_concept",
                "excludes_rule",
                "reveals_tacit",
                "supersedes",
            ],
        },
        "quality_metrics": quality_metrics,
        "entities": {
            "CompType": [
                {"id": "CompType:algorithm", "label": "알고리즘/모델링 경진대회"},
                {"id": "CompType:development", "label": "AI 에이전트/웹서비스 개발 해커톤"},
                {"id": "CompType:idea", "label": "아이디어/시각화/기획 해커톤"},
            ],
            "DomainConcept": [
                {
                    "id": c["id"],
                    "category": c["category"],
                    "name": c["name"],
                    "default_gap_route": c["default_gap_route"],
                    "default_storage": c["default_storage"],
                }
                for c in CONCEPT_DEFS
            ],
            "Competition": competitions_nodes,
        },
        "semantic_relations": SEMANTIC_RELATIONS,
        "explicit_rules": explicit_rules,
        "rule_gaps": rule_gaps,
        "tacit_knowledge": tacit_instances,
        "human_corrections": human_corrections,
        "edges_summary": {
            "total_edges": len(edges),
            "by_relation": dict(Counter(e["rel"] for e in edges)),
        },
    }
    return payload


def main() -> None:
    payload = build_domain_ontology()
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    qm = payload["quality_metrics"]
    print(f"Generated {OUTPUT_PATH.name} ({OUTPUT_PATH.stat().st_size:,} bytes)")
    print(f"  Competitions : {qm['competitions_analyzed']} | Pure Q&As: {qm['pure_qa_analyzed']} (Staff-answered: {qm['staff_answered_analyzed']})")
    print(f"  Q&A Concept Coverage : {qm['qa_concept_coverage_pct']}%")
    print(f"  Explicit Rules       : {qm['explicit_rules_extracted']} (avg {qm['avg_explicit_rules_per_comp']}/comp)")
    print(f"  Rule Gaps Detected   : {qm['rule_gaps_detected']}")
    print(f"  Tacit Knowledge      : {qm['tacit_knowledge_rules']} rules ({qm['tacit_cross_comp_generalizable_pct']}% multi-comp)")
    print(f"  Human Corrections    : {qm['human_corrections_captured']}")
    print(f"  Graph Edges          : {payload['edges_summary']}")


if __name__ == "__main__":
    main()
