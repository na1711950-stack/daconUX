# 기능 ⇔ 서비스 기획서 양방향 온톨로지 (`ONTOLOGY.md`)

> **원본 그래프(SSOT)**: [service_ontology.json](file:///C:/Users/lynn3/Desktop/dacon/ontology/service_ontology.json)  
> **대상 기획서**: [SERVICE_PROPOSAL_V1.md](file:///C:/Users/lynn3/Desktop/dacon/SERVICE_PROPOSAL_V1.md)  
> **정합성 검증 CLI**: [sync_check.py](file:///C:/Users/lynn3/Desktop/dacon/ontology/sync_check.py)

---

## 1. 온톨로지 목적
앞으로 새로운 기능을 추가·변경하거나 기획서를 수정할 때 **"어느 코드/API/UI 변경이 기획서의 어느 섹션(`SEC-01`~`SEC-08`)과 KPI에 영향을 주는지"**를 누락 없이 양방향으로 추적하기 위한 지식 그래프입니다.

---

## 2. 메타모델 (클래스 & 양방향 관계)

```mermaid
flowchart LR
    PROB["Problem (PROB-01~05)"]
    FEAT["Feature (FEAT-01~03)"]
    CAP["Capability (CAP-01~17)"]
    AI["AIAgentComponent (AI-01~07)"]
    API["APIEndpoint (API-01~18)"]
    UI["UISurface (UI-01~08)"]
    SCN["Scenario (SCN-01~03)"]
    KPI["MetricGate (KPI-01~07)"]
    SEC["ProposalSection (SEC-01~08)"]

    FEAT -->|"addresses / addressed_by"| PROB
    FEAT -->|"composed_of / part_of"| CAP
    CAP -->|"powered_by / powers"| AI
    CAP -->|"implemented_by_api"| API
    CAP -->|"implemented_by_ui"| UI
    CAP -->|"exercised_in"| SCN
    FEAT -->|"verified_by"| KPI

    PROB -.->|"documented_in"| SEC
    FEAT -.->|"documented_in"| SEC
    CAP -.->|"documented_in"| SEC
    AI -.->|"documented_in"| SEC
    SCN -.->|"documented_in"| SEC
    UI -.->|"documented_in"| SEC
    KPI -.->|"documented_in"| SEC
```

---

## 3. 양방향 추적 매트릭스 (기능 ⇔ 기획서 ⇔ 구현 ⇔ 검증)

### 3.1 기능 → 기획서 정방향 매핑 (기능 변경 시 수정할 기획서 섹션)

| 핵심 기능 | 세부 기능 (`CAP`) | 상태 | 구현 API / UI / AI | 대응 기획서 섹션 | 검증 게이트 |
|---|---|---|---|---|---|
| **`FEAT-01`**<br>공고 사전 감사기 | `CAP-01` 메타×본문·IP 교차검증 + 누락 6종 | implemented | `API-05`, `UI-02`, `AI-03` | `SEC-01`, `SEC-03`, `SEC-04`, `SEC-05`, `SEC-06`, `SEC-08` | `KPI-01`, `KPI-02` |
| | `CAP-02` 3-Way 충돌 해소(A/B/직접입력) & 일괄패치 | implemented | `API-06`, `UI-02` | `SEC-03`, `SEC-05`, `SEC-06` | `KPI-01`, `KPI-02` |
| | `CAP-03` AI 심층 문맥 감사 | implemented | `API-14`, `UI-02`, `AI-03/05` | `SEC-03`, `SEC-04`, `SEC-05`, `SEC-06` | `test_app.py#7` |
| | `CAP-04` 신규 공고 초안 등록·즉시 검사 | implemented | `API-03`, `UI-08` | `SEC-05`, `SEC-06`, `SEC-07` | `test_app.py#8` |
| **`FEAT-02`**<br>Pre-flight · 5-Way · 자동답변 | `CAP-05` 실시간 Pre-flight 하이브리드 RAG | implemented | `API-07`, `UI-07`, `AI-01` | `SEC-01`, `SEC-03`, `SEC-04`, `SEC-05`, `SEC-06` | `KPI-04` |
| | `CAP-06` 5-Way 라우팅 · 저장정책 · D1 필수 슬롯 | implemented | `API-07`, `UI-07`, `AI-02` | `SEC-03`, `SEC-04`, `SEC-05`, `SEC-06`, `SEC-08` | `KPI-03`, `KPI-05` |
| | `CAP-07` A/B 비동기 AI 자동답변 · 출처 · 알림 | implemented | `API-08/13`, `UI-06/07`, `AI-04/05` | `SEC-03`, `SEC-04`, `SEC-05`, `SEC-06` | `KPI-03`, `test_app.py#10` |
| | `CAP-08` 운영진 AI 정책 및 Pluggable LLM 제어 | implemented | `API-11/12/17/18`, `UI-04/08`, `AI-05/06` | `SEC-04`, `SEC-05`, `SEC-06`, `SEC-07` | `test_app.py#11` |
| | `CAP-15` 2단계 역할 분리 안전 게이트 (Default-to-Human + 이진 LLM Entailment) | implemented | `API-07/08/13`, `AI-07` | `SEC-04`, `SEC-05`, `SEC-08` | `KPI-07`, `test_app.py#13~14` |
| | `CAP-17` 잠긴 정책(`policy/triage_policy_v1.json`) · SHA-256 · 5단계 비보상형 게이트 & Evidence ID | implemented | `API-05/07/11/13`, `AI-02/07` | `SEC-03`, `SEC-04`, `SEC-08` | `test_app.py#16` |
| | `CAP-13` 한국어 Dense Embedding 검색 고도화 | **planned** | Phase 4 | `SEC-07`, `SEC-08` | `KPI-05` (90%↑) |
| **`FEAT-03`**<br>HITL 승인 · Living 공고 동기화 | `CAP-09` 운영진 코파일럿(선례·초안·일괄트리아지) | implemented | `API-15/16`, `UI-03`, `AI-01/05` | `SEC-03`, `SEC-04`, `SEC-05`, `SEC-06` | `test_app.py#7` |
| | `CAP-10` 1-Click 승인 · FAQ · Patch Diff · 재색인 | implemented | `API-09`, `UI-03/05`, `AI-01` | `SEC-01`, `SEC-03`, `SEC-05`, `SEC-06`, `SEC-08` | `KPI-06`, `test_app.py#6` |
| | `CAP-11` 상태인식 Living 공고 · 신뢰도 분리 보드 | implemented | `API-01/02/04/10`, `UI-01/05/06` | `SEC-05`, `SEC-06`, `SEC-07` | `test_app.py#1` |
| | `CAP-12` DB 영속화 및 낙관적 동시성 제어 | **planned** | Phase 4 | `SEC-07`, `SEC-08` | - |
| | `CAP-14` 실서비스 OAuth·Webhook·Slack/SMTP·PII 마스킹 | **planned** | Phase 4 | `SEC-07`, `SEC-08` | - |
| | `CAP-16` AI-Native 참가자용 공고+Q&A 확정 규칙 통합 내보내기 | **planned** | Phase 4 | `SEC-02`, `SEC-06`, `SEC-07` | - |

### 3.2 기획서 → 기능 역방향 매핑 (기획서 섹션별 근거 노드)

| 기획서 섹션 | 직접 대응 엔티티 |
|---|---|
| `SEC-01` 제안 요약 | `FEAT-01`, `FEAT-02`, `FEAT-03` |
| `SEC-02` 문제 정의 및 근거 | `PROB-01`, `PROB-02`, `PROB-03`, `PROB-04`, `PROB-05` |
| `SEC-03` 핵심 기능 | `FEAT-01~03`, `CAP-01/02/05/07/09/10/17` |
| `SEC-04` AI 활용 계획 | `AI-01~07`, `CAP-03/06/08/15/17` |
| `SEC-05` 사용자 시나리오 | `SCN-01`, `SCN-02`, `SCN-03` (및 각 시나리오가 실행하는 `CAP-01~11, 15`) |
| `SEC-06` UX/UI 설계 방향 | `UI-01~08`, `CAP-11`, `CAP-16` |
| `SEC-07` 구현 계획 | `CAP-04`, `CAP-12`, `CAP-13`, `CAP-14`, `CAP-16` (+ 전 `CAP`의 `status`/`phase`) |
| `SEC-08` 기대 효과 및 검증 계획 | `KPI-01~07` |

---

## 4. 향후 기능 추가·변경 시 동기화 절차 (SOP)

1. **기능 추가/변경 시 (Code → Proposal)**:
   - `ontology/service_ontology.json`에 새 `Capability`(`CAP-xx`), `APIEndpoint`, `UISurface` 노드와 엣지(`part_of`, `documented_in`, `implemented_by_*`, `exercised_in`)를 추가하거나 `status`를 `planned` → `implemented`로 갱신합니다.
   - 영향 분석 실행:
     ```powershell
     python ontology/sync_check.py --impact CAP-13
     ```
   - 출력된 `ProposalSection` 목록(`SEC-03`, `SEC-07`, `SEC-08` 등)에 맞춰 `SERVICE_PROPOSAL_V1.md`를 업데이트합니다.
2. **기획서 수정 시 (Proposal → Code)**:
   - 특정 섹션 변경 시 연결된 기능·API·UI·테스트를 역추적합니다:
     ```powershell
     python ontology/sync_check.py --section SEC-04
     ```
3. **강제 훅 & 정합성 자동 검증 (푸시 기준 게이트)**:
   - 소규모 수정이나 중간 WIP 커밋은 막지 않고, **원격 저장소로 푸시(`git push`)하는 시점**에 푸시 대상 전체 커밋 범위(`<remote_sha>..<local_sha>`)를 합산 검사합니다.
   - **Git Pre-push 훅** (`.githooks/pre-push`, `git config core.hooksPath .githooks`): 푸시 시 `python ontology/sync_check.py --enforce-diff --push --stdin-refs` 자동 실행 → 한쪽만 변경된 푸시 차단.
   - **AI 에이전트 훅** (`.agents/hooks.json` → `.agents/hooks/enforce_sync.py`):
     - `PreToolUse` 훅: `git push --no-verify` 우회 시도 및 미동기화 푸시를 실행 전 차단(`{"decision": "deny"}`).
   - **워크스페이스 규칙** (`AGENTS.md`): 모든 에이전트가 작업 시작 시 푸시 기준 양방향 동기화 계약을 자동 로드.
   - 수동 사전 점검 명령:
     ```powershell
     python ontology/sync_check.py --enforce-diff --push
     ```
   - 검증 항목: ① 모든 엣지 참조 무결성 ② `app.py`의 모든 Route가 `APIEndpoint` 노드에 등록되어 있는지 ③ `static/index.html`에 선언된 `dom_ids`가 실제로 존재하는지 ④ `SERVICE_PROPOSAL_V1.md`에 모든 `SEC-*` 앵커가 존재하는지 ⑤ `implemented` 기능의 `code_refs` 파일·심볼이 실제로 존재하는지 ⑥ **푸시 범위 기준 양방향 변경 강제(`CODE_TO_PROPOSAL` & `PROPOSAL_TO_CODE`)**.
