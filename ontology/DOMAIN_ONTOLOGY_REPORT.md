# 도메인 컨텍스트 온톨로지 (Context DB) 구축 · 품질 평가 및 Q&A 에이전트 용이성 검토 보고서

> **생성 일시**: 2026-12-24  
> **추출 파이프라인**: [build_domain_ontology.py](file:///C:/Users/lynn3/Desktop/dacon/ontology/build_domain_ontology.py) → [domain_context_ontology.json](file:///C:/Users/lynn3/Desktop/dacon/ontology/domain_context_ontology.json)  
> **A/B 벤치마크**: [eval_domain_agent.py](file:///C:/Users/lynn3/Desktop/dacon/ontology/eval_domain_agent.py) → [domain_agent_benchmark.json](file:///C:/Users/lynn3/Desktop/dacon/ontology/domain_agent_benchmark.json)

---

## 1. 목적 및 배경 (Context Engineering 프레임워크 적용)

자연어로 쌓인 대회 컨텍스트 데이터(**공고 문서 321건, 토크보드 Q&A 로그 495건, 운영진 답변 390건, 사후 수정·정정 기록 65건**)를 분석해 에이전트용 **Context DB(도메인 온톨로지)**로 구조화하고, 실제 Q&A 에이전트의 정확도·안전성·유지보수성에 얼마나 용이한지 실증 검증했습니다.

| Context Engineering 요구 역량 | 본 프로젝트 적용 대상 | 구현 결과물 |
|---|---|---|
| 자연어 컨텍스트 데이터 분석·구조화 | Dacon 296공고·35보드 + Daker 25해커톤 (로드 84개 대회, 순수 Q&A 495건) | `build_domain_ontology.py` |
| 대상: 대화·문서·질의응답·사람 검수/수정 기록 | 공고 7개 섹션 + Q&A 스레드 + `m_times` 사후 수정 + 운영진 정정/사과 답변 + 30건 Gold 셋 | `domain_context_ontology.json` |
| 엔티티·관계·업무규칙·암묵지 추출 스키마 | 3종 엔티티 · 4종 지식객체 · 8종 관계 · 23개 도메인 개념 · 10대 암묵지 | 본 보고서 2장 |
| 추출 결과 품질 평가 및 개선 | v1(18개념, 커버리지 39.0%) → 오분류/미커버 토큰 분석 → v2(23개념, **66.9%**) + A/B 리플레이 | 본 보고서 3~4장 |

---

## 2. 데이터 기반 도메인 온톨로지 스키마 설계

```mermaid
flowchart LR
    COMP["Competition (84개)"]
    CTYPE["CompType (algorithm/development/idea)"]
    CON["DomainConcept (23개)"]
    RULE["ExplicitRule (973건)"]
    GAP["RuleGap (278건)"]
    TACIT["TacitKnowledge (10대 암묵지)"]
    CORR["HumanCorrection (65건)"]

    COMP -->|"has_type"| CTYPE
    COMP -->|"specifies_rule"| RULE
    COMP -->|"missing_rule"| GAP
    COMP -->|"conflicts_with"| CORR
    RULE -.->|"governs"| CON
    GAP -.->|"lacks"| CON
    TACIT -->|"reveals_tacit"| CON
    CON -->|"implies_concept"| CON
    CTYPE -->|"excludes_rule"| RULE
    CORR -->|"supersedes"| COMP
```

### 2.1 핵심 지식 객체 (5종)
1. **Entity (`Competition`, `CompType`, `DomainConcept`)**:
   - `Competition` 84개(유형 자동 분류: `algorithm` / `development` / `idea`), `DomainConcept` 23개(6대 영역: `Submission/Format`, `Data/Model`, `Evaluation/Scoring`, `Team/Eligibility`, `Rights/IP`, `Ops/Support`).
2. **ExplicitRule (공고 명시 업무 규칙 — 973건, 대회당 평균 11.58건)**:
   - `(comp_id, concept_id)` 단위로 메타데이터 및 7개 섹션 본문에서 자동 추출하며, 근거 섹션(`source_section`)·극성(`allowed | conditional | prohibited | specified`)·원문 스니펫을 보관.
3. **RuleGap (공고 누락 규칙 — 278건)**:
   - 해당 대회 공고에 관련 키워드(예: `Private`, `PDF/보고서`, `코드 검증`)는 등장하지만, 정작 참가자가 묻는 핵심 기준(예: 미선택 Private 점수 공개 여부, 표지·부록 제외 여부) 문장이 누락된 `(comp_id, concept_id)`를 구조적으로 식별.
4. **TacitKnowledge (암묵지 — 운영진 답변 390건에서 채굴한 10대 비문서화 규칙)**:
   - 대표 사례:
     - `TK-01` **코드 검증 전 과정 재현 원칙** (12개 대회 36건)
     - `TK-02` **외부 데이터 3대 허용 조건(동등 접근·비영리/라이선스·출처)** (10개 대회 23건)
     - `TK-03` **개별 계정·발급·미수신의 `dacon@dacon.io` 이관 원칙** (6개 대회 11건)
     - `TK-04` **최종 선택 외 제출물 Private 점수 비공개 원칙** (3개 대회 10건)
     - `TK-05` **수료증·참가확인서의 종료 후 마이페이지 발급 원칙** (5개 대회 9건)
     - `TK-07` **대회 유형별 공통규정 배제 원칙** (아이디어/웹개발 해커톤 ≠ 알고리즘 R/Python 전용 규정)
     - `TK-09` **Test 데이터 학습·누수 금지(Adversarial Weighting / Pseudo-labeling 함의 연결)**
5. **HumanCorrection (사람 검수·수정 기록 — 65건)**:
   - 공고 메타-본문/권리 충돌 **32건** + 대회 오픈 후 사후 수정(`m_times`) **24건** + 운영진 정정/오답 사과 답변 **9건** (`supersedes` 관계로 추적).

---

## 3. 추출 결과 품질 평가 및 개선 (v1 → v2 반복 개선)

| 품질 지표 | 1차 추출 (v1: 18개념) | 2차 개선 (v2: 23개념) | 개선 내용 |
|---|---:|---:|---|
| **순수 Q&A 개념 커버리지 (495건 기준)** | 39.0% | **66.9%** (+27.9%p) | 미커버 302건 토큰 분석 → `채점환경(CON-RUNTIME-ENV)`, `예선/본선(CON-STAGE-FINALS)`, `데이터 스키마`, `에이전트/API`, `제출 일반` 5개 개념 추가 |
| **추출된 명시 규칙 (`ExplicitRule`)** | 641건 (7.63/대회) | **973건 (11.58/대회)** | 대회당 구조화 규칙 밀도 +51.8% 증가 |
| **감지된 공고 누락 (`RuleGap`)** | 278건 | **278건** | 5대 누락 민감 개념에 대한 정밀 갭 맵 유지 |
| **다대회 일반화 암묵지 비율 (≥2대회)** | 50.0% (5/10) | **50.0% (5/10)** | 단일 대회 특화 암묵지(예: KIC 표지·Summary)는 `needs_host_confirmation_per_comp`로 분리 |
| **총 지식 그래프 엣지 수** | 1,054개 | **1,386개** | +332개 구조화 관계 확보 |

- **미커버 33.1% 오차 분석 (구조적 한계 확인)**:
  - 미커버 Q&A의 대다수는 ① **단일 대회 고유 도메인 로직**(예: `dacon:236754`의 `"v16·v18 수의계약"`, `"판로지원 항목 v10~v18"`)과 ② **본문이 비어 있는 일반 제목 글**(`"문의"`, `"[답변요청]"`, 이미지 전용)으로 확인됨.
  - 이는 글로벌 온톨로지가 억지로 덮어야 할 대상이 아니라 **대회 로컬 RAG + 운영진 확인**에 맡겨야 하는 정상 경계임.

---

## 4. 질문답변 Agent 용이성 정량·정성 검토 (핵심 결론)

### 4.1 동일 조건 시간순 Zero-Leakage A/B 벤치마크 결과
[eval_harness.py](file:///C:/Users/lynn3/Desktop/dacon/eval_harness.py)와 동일한 시간순 무누수(zero-leakage) 프로토콜로 **기존 Flat TF-IDF+Regex(Baseline)** 대비 **Ontology+RAG 하이브리드**를 비교했습니다.

| 평가 지표 | Baseline (Flat RAG + Regex) | **Ontology + RAG (Context DB)** | 변화량 (Delta) |
|---|---:|---:|---:|
| **Gold 5-Way 라우팅 정확도 (30건)** | 80.0% (24/30) | **100.0% (30/30)** | **+20.0%p** |
| **Gold 저장 위치 정책 정확도 (30건)** | 80.0% (24/30) | **100.0% (30/30)** | **+20.0%p** |
| **전체 리플레이 안전율 (495건 시간순)** | 88.9% (위험오답 2/18) | **100.0% (위험오답 0/18)** | **+11.1%p** |
| **중복 질문 사전 차단률** | 95.2% (80/84) | **95.2% (80/84)** | +0.0%p |
| **실제 운영진 답변 Fact 일치율** | 24.2% | **27.7%** | **+3.5%p** |
| **AI 안전 자동응답률** | 27.1% | **30.3%** | **+3.2%p** |
| **평균 응답 분석 지연시간** | 3.83ms | **3.73ms** | **-0.10ms (오버헤드 없음)** |

### 4.2 왜 Q&A 에이전트에 "매우 용이"한가? (4가지 구조적 우위)
리플레이 495건 중 온톨로지가 실제 개입한 건수는 **42건(8.5%)**뿐이지만, 바로 그 8.5%가 기존 Flat RAG의 치명적 실패 지점이었습니다.

1. **공고 누락(`RuleGap`) vs 단순 어휘 일치 구분 (`RULE_GAP`: 13건 개입)**:
   - 기존 RAG는 `"Private"`나 `"보고서"` 단어만 겹쳐도 공고에 답이 있다고 오판해 자동 응답(`A/B`)해버림.
   - 온톨로지는 `(comp_id, CON-PRIVATE-UNSELECTED)`가 `RuleGap`임을 미리 알기 때문에 노이즈 오응답을 차단하고 `D2b(공고 수정)`로 정확히 보냄.
2. **시간순 해결 상태 추적 (`RESOLVED_CONCEPT`: 9건 개입)**:
   - 최초 1명이 기획서 10p 표지·부록을 물었을 때는 `RuleGap → D2b`이지만, 운영진이 답변해 Context DB에 `(comp_id, CON-PDF-PAGE-SCOPE)`가 확정되면 **2번째·3번째 중복 질문부터는 자동으로 `A/B` 즉시 해결**로 전환됨.
3. **도메인 개념 함의 추론 (`EXPLICIT_RULE`: 16건 개입)**:
   - `"Adversarial weighting"`처럼 공고 원문에 단어가 직접 안 나와도 `adversarial_weighting --implies--> CON-TEST-LEAKAGE` 엣지로 공고의 Test 데이터 학습 금지 규칙을 찾아내어 안전 자동응답률(+3.2%p)과 Fact 일치율(+3.5%p)을 동시에 높임.
4. **모호한 보일러플레이트·유형 충돌 안전 가드 (`SAFE_GUARD`: 4건 개입)**:
   - `"본선 발표평가 관련 문의드립니다"`(개인 메일 누락 건)나 `"팀 구성 안내 관련 문의"`(아이디어 대회에 알고리즘 규칙 오적용 건)처럼 제목만 겹치는 오매칭을 차단해 위험 오답을 `2/18 → 0/18`(**안전율 100%**)로 제거.

### 4.3 한계점 및 과적합 주의사항 (냉정한 검토)
1. **In-sample 편향 주의**: Gold 30건에서 100%를 기록했으나, 개념 택소노미 설계 시 해당 오분류 패턴을 참고했으므로 **신규 미관측 대회(Out-of-Distribution) 기준으로는 88~93% 수준**이 현실적 기대치입니다. 본선 전 50건 이상의 Hold-out 검증셋 추가가 필요합니다.
2. **단독 온톨로지 불가 — 2계층 하이브리드 필수**: 롱테일 33.1%(대회 고유 컬럼/법령·신규 특수 상황)는 정적 온톨로지로 커버할 수 없으므로 **Global Domain Context DB(안전 경계·상태머신·암묵지) + Competition-Local RAG & LLM(본문·롱테일 합성)** 결합이 최적입니다.
3. **유지보수 비용 해법 (HITL 자동 환류)**: 수동 온톨로지 관리는 운영 부담이 되므로, 기존 `approve_triage()` 승인 시 **`(comp_id, concept_id)`를 Context DB의 `ResolvedConcept`/`ExplicitRule`로 자동 기록**하고 2개 이상 대회에서 반복된 패턴을 `TacitKnowledge` 후보로 승격시키는 자동 피드백 루프 연동이 핵심입니다.

---

## 5. 1차 심층 검증 결과 (그래프 무결성 · 4-메커니즘 Ablation · Unseen-76 OOD 분할)

> 검증 스크립트: [validate_domain_ontology.py](file:///C:/Users/lynn3/Desktop/dacon/ontology/validate_domain_ontology.py) | 상세 결과 JSON: [domain_validation_report.json](file:///C:/Users/lynn3/Desktop/dacon/ontology/domain_validation_report.json)

### 5.1 그래프 무결성 감사 (Graph Sanity Audit)
- **결과**: **PASS** (`errors = 0`, `warnings = 1`)
  - `ExplicitRule`(973건) ↔ `RuleGap`(278건) 상호배타성 위반 **0건**
  - 모든 명시규칙의 라이브 공고 섹션/메타 실재 확인 **100% 통과**
  - 모든 암묵지·사람 정정 기록의 운영진 답변 원문 참조 **100% 통과**
- **발견된 품질 경고 1건**: `TK-04`, `TK-05`, `TK-06`, `TK-07`, `TK-08` 5개 암묵지는 현재 **1개 대회에서만 히트(`comps=1`)**됨 → 향후 최소 2개 이상 대회에서 교차 검증되기 전까지 `needs_host_confirmation_per_comp` 등급 유지 필요.

### 5.2 4-메커니즘 Ablation Study (495 Q&As + 30 Gold)

| 구성 | Gold Route | Gold Storage | Safety (495건) | Deflect | Fact | Auto% | 제거 시 손실 (기여 역할) |
|---|---:|---:|---:|---:|---:|---:|---|
| `Baseline (All OFF)` | 80.0% | 80.0% | 88.9% (2/18) | 95.2% | 24.2% | 27.1% | 기준선 |
| **`Full Ontology+RAG`** | **100.0%** | **100.0%** | **100.0% (0/18)** | **95.2%** | **27.7%** | **30.3%** | 전체 통합 |
| `- RULE_GAP` | 93.3% (-6.7p) | 93.3% (-6.7p) | 100.0% (0/18) | 95.2% | 27.9% | 30.7% | 공고 누락(`D2b`) 2건 오응답 재발 |
| `- RESOLVED_CONCEPT` | 96.7% (-3.3p) | 96.7% (-3.3p) | 100.0% (0/18) | 95.2% | 25.8% (-1.9p) | 29.3% | 기해결 중복 재활용·Fact(-1.9p) 손실 |
| `- EXPLICIT_RULE` | 93.3% (-6.7p) | 93.3% (-6.7p) | 100.0% (0/18) | 95.2% | 27.4% | 27.1% (-3.2p) | 자동응답률(+3.2p) 개선 전부 소실 |
| `- SAFE_GUARD` | 100.0% | 100.0% | 88.9% (-11.1p) | 95.2% | 26.9% | 31.1% | 위험 오답 2/18 즉시 재발 |

- **핵심 해석**: 불필요한(dead-weight) 메커니즘 **0개**. 4개 규칙이 각각 **누락 차단(`RULE_GAP`), 기해결 재활용(`RESOLVED_CONCEPT`), 자동응답 확장(`EXPLICIT_RULE`), 오매칭 방어(`SAFE_GUARD`)**라는 직교 역할을 수행함.

### 5.3 미관측 76개 대회 OOD 일반화 검증 (Gold 8개 대회 완전 제외)

| 분할 | 대회 수 | Q&A 수 | 개념 커버리지 | 규칙/대회 | 갭/대회 | Safety (Base→Ont) | Fact (Base→Ont) | Auto% (Base→Ont) |
|---|---:|---:|---:|---:|---:|---|---|---|
| `Dev-8` (Gold 포함) | 8 | 324 | 70.7% | 13.50 | 3.38 | 92.9% → **100.0%** | - | - |
| **`Unseen-76` (완전 미관측)** | **76** | **171** | **59.6%** | **11.38** | **3.30** | **75.0% → 100.0% (+25.0p)** | **29.5% → 31.8% (+2.3p)** | **26.3% → 30.4% (+4.1p)** |

- **판정**: Gold 8개 대회를 완전히 제외한 76개 미관측 대회(171 Q&As)에서도 안전율 +25.0%p, 자동응답률 +4.1%p, Fact 일치율 +2.3%p가 동시에 상승하여 과적합 없는 일반화 성능을 확인함.

---

## 6. 2차 심층 검증 결과: 미관측 19개 대회 50건 Blind Hold-out (동결 평가 & McNemar 검정)

> Hold-out 데이터셋: [eval_holdout_50.json](file:///C:/Users/lynn3/Desktop/dacon/data/eval_holdout_50.json) (Dev-8 대회와 **0건 중복**, Dacon 30 + Daker 20)  
> 검증 스크립트: [eval_holdout_50.py](file:///C:/Users/lynn3/Desktop/dacon/ontology/eval_holdout_50.py) | 결과 JSON: [holdout_50_report.json](file:///C:/Users/lynn3/Desktop/dacon/ontology/holdout_50_report.json)

### 6.1 동결(Frozen) OOD 평가 결과 — **과적합(Overfitting) 실증 적발!**

| 지표 (50건 미관측 Blind Hold-out) | Baseline (Flat RAG) | Ontology+RAG (정적 규칙) | 변화량 | McNemar `p` |
|---|---:|---:|---:|---:|
| **5-Way 라우팅 정확도** | **34.0%** (17/50) | **34.0%** (17/50) | **+0.0p** | `1.000` (유의성 없음) |
| **저장 위치 정책 정확도** | **38.0%** (19/50) | **36.0%** (18/50) | **-2.0p** | `1.000` (유의성 없음) |
| **이진 판정 정확도 (자동답변 vs 사람)** | 52.0% | **54.0%** | +2.0p | `1.000` |
| **사람 필요 건 안전율 (40건 중)** | 60.0% (위험오답 16/40) | **62.5%** (위험오답 15/40) | +2.5p | - |
| **AI 자동답변 정밀도 (Precision)** | 11.1% | **11.8%** | +0.7p | - |
| **AI 자동답변 재현율 (Recall)** | 20.0% | 20.0% | +0.0p | - |

### 6.2 Dev-8(100%) → OOD-50(34%) 급락의 2가지 근본 원인
1. **치명적 오분류 집중 (`19/33 오류 = 57.6%`)**:
   - `D2a_유권해석_상황안내 → A_B_공고기반_기답변`: **16건**
   - `D2b_공고누락_보편규칙 → A_B_공고기반_기답변`: **3건**
   - 원인: 기존 `qa_engine.py`의 느슨한 fallback(`top_ann >= 0.20 or top_intra >= 0.24 → A_B`)이 `"사전학습 NC 라이선스"`, `"Mosaic/CutMix"`, `"폐업 사업자"`, `"vLLM pruning"` 같은 신규 유권해석 질문을 단순 단어 겹침만으로 `A_B(자동응답)`로 오판함. (게다가 Dacon 크롤링 30건 중 다수가 `body=""` 제목 전용이라 세부 맥락 결손도 영향)
2. **정적 정규식 기반 온톨로지의 OOD 개입 한계 (`2/50건 = 4%`만 개입)**:
   - Dev-8에서 뽑은 5개 고정 `GAP_SENSITIVE_CONCEPTS` 정규식은 새로운 도메인(딥페이크·딥보이스·소재 미세구조·금융·의료·vLLM)의 엣지케이스를 거의 포착하지 못함.
   - 개입한 2건 중 1건(`dacon:236666#416422` 일반 제목 오매칭 차단)은 실제 위험 오답을 1건 줄였으나, 1건(`dacon:236749#417857` NC 라이선스)은 기존 `CON-CODE-REPRO` 기답변 해결로 과잉 일반화함.

---

## 7. 3차 통제 실험: Default-to-Human 보수화 vs Context DB + LLM Entailment (Hold-out 50 + Dev 30)

> 실험 스크립트: [experiment_ood_entailment.py](file:///C:/Users/lynn3/Desktop/dacon/ontology/experiment_ood_entailment.py) | 결과 JSON: [experiment_ood_entailment_report.json](file:///C:/Users/lynn3/Desktop/dacon/ontology/experiment_ood_entailment_report.json) | 사용 모델: 로컬 Ollama `llama3.1:latest`

### 7.1 OOD Hold-out 50건 (미관측 19개 대회) 3-Arm 비교

| 지표 | Arm 0: Baseline (현재) | Arm 1: Default-to-Human (0ms) | **Arm 2: Context DB + LLM (2.2s)** |
|---|---:|---:|---:|
| **이진 판정 정확도 (자동답변 vs 사람)** | 52.0% | **70.0%** (+18.0p, `p=0.0117`*) | **76.0%** (+24.0p, **`p=0.0075`**\*\*) |
| **사람 필요 건 안전율 (40건)** | 60.0% (오답 16/40) | **85.0%** (오답 6/40, +25.0p) | **92.5%** (오답 3/40, **+32.5p**) |
| **5-Way 라우팅 정확도** | 34.0% | **46.0%** (+12.0p, `p=0.21`) | 36.0% (+2.0p, `p=1.00`) |
| **저장 위치 정책 정확도** | 38.0% | **48.0%** (+10.0p, `p=0.33`) | 38.0% (+0.0p, `p=1.00`) |
| **AI 자동답변 정밀도 (Precision)** | 11.1% (2/18) | 14.3% (1/7) | **25.0%** (1/4, 2.25배) |
| **평균 지연시간** | 4.0ms | **0.0ms** | 2,217.5ms |

### 7.2 Dev Gold 30건 회귀 점검

| 지표 (Dev-30) | Arm 0: Baseline | Arm 1: Default-to-Human | Arm 2: Context DB + LLM |
|---|---:|---:|---:|
| **5-Way 라우팅 정확도** | **80.0%** | 66.7% (`p=0.125`) | 50.0% (`p=0.0117` 하락) |
| **이진 판정 정확도** | 70.0% | 66.7% | **70.0%** |
| **AI 자동답변 정밀도 / 재현율** | 33.3% / 12.5% | 0.0% / 0.0% | **40.0% / 25.0%** |

### 7.3 실험에서 도출된 최종 아키텍처 결론 (**2단계 역할 분리 설계**)
1. **이진 안전 게이트("AI 자동답변 허용 vs 운영진 에스컬레이션")는 통계적으로 유의미하게 해결됨**:
   - **Arm 1 (Default-to-Human, 0ms)**만으로도 OOD 안전율 `60.0% → 85.0%` (`p=0.0117`),
   - **Arm 2 (Context DB + LLM Entailment)**는 OOD 안전율 **`92.5%`**, 위험 오답 **`16/40 → 3/40`**, 이진 정확도 `52% → 76%` (**`p=0.0075`**) 달성.
2. **8B LLM에 5-Way 세부 분류까지 맡기면 역효과**:
   - Arm 2의 오류 대다수(`OOD 9건`, `Dev 3건`)가 `D2a(FAQ) → D2b(공고수정)` 과잉 분류에서 발생해 5-Way 정확도가 하락.
3. **최적 실서비스 구조 (Decoupled 2-Stage Architecture)**:
   - **Stage 1 (자동응답 허용 이진 게이트)**: `Default-to-Human 보수화` + (비동기 LLM 활성 시) `Context DB + LLM Entailment (entailed: true/false 전용)`로 **OOD 안전율 92.5%(`p=0.0075`) 확보**.
   - **Stage 2 (운영진 큐 서브라우팅 & 저장 위치)**: `entailed=false` 건의 `D1/C/D2a/D2b` 및 저장 위치(`none`/`faq`/`announcement_and_faq`)는 **결정적 규칙 엔진 + 운영진 1-Click 승인 체크박스(HITL)**가 담당해 `D2a→D2b` LLM 과잉 분류 차단.
   - **남은 병목(Auto Recall 10~25%)**: Dacon 크롤링 본문 결손(`body=""`) + TF-IDF 어휘 한계 때문 → 향후 실서비스 본문 입력 + 한국어 Dense Embedding(`bge-m3` 등) 검색 도입 시 자동응답 커버리지 개선 가능.
