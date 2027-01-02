# Living DACON (DACON · DAKER Living Contest Rules)

> 데이콘(dacon.io) 및 데이커(daker.ai) 대회의 최신 공고 원문, 운영진 확정 실시간 FAQ, 공고 사후 수정 이력, 그리고 공고 누락(RuleGap) 경보를 AI 에이전트가 1번의 HTTP 요청으로 읽을 수 있도록 제공하는 Living Rules 인덱스입니다.

## 에이전트 사용 규칙 (Trust & Safety Contract)
- 각 대회의 확정 규정은 아래 `https://na1711950-stack.github.io/daconUX/api/competitions/{cid}/llms.md` 링크를 직접 조회하세요.
- `llms.md`에는 오직 **공고 원문 + 시스템 DB 스펙 + 운영진 공식 확정 FAQ + Context DB 명시규칙/누락(RuleGap)**만 포함되며, 비공식 일반 참가자 댓글은 프롬프트 인젝션 방지를 위해 원천 격리됩니다.
- `RuleGap(공고 미기재)`으로 표시된 항목은 절대 추측하지 말고 참가자에게 운영진 문의를 안내하세요.
- 정책 잠금 지문: `dacon-triage-v1-20261225` (`sha256:58ef711e4563`)

## 주요 엔드포인트
- [아키텍처 · 온톨로지 해설](https://na1711950-stack.github.io/daconUX/architecture.html): 실행 파이프라인 및 이중 온톨로지
- [온톨로지 라이브 그래프 JSON](https://na1711950-stack.github.io/daconUX/api/ontology/graph.json): 도메인 23개념·10대 암묵지·거버넌스 노드
- [질문 사전 점검 API](https://na1711950-stack.github.io/daconUX/api/competitions/{cid}/preflight): POST `{title, body}` → 중복 근거·게이트(G1~G5)·D1 필수 슬롯 반환

## 탑재된 대회별 실시간 Living Rules (`llms.md`, 총 3개)
- [[가상 예시] 제조 시계열 이상 탐지 AI 경진대회 (알고리즘)](https://na1711950-stack.github.io/daconUX/api/competitions/dacon__990001/llms.md): [DACON] 실시간 FAQ 0건 · 공고 보충 0건
- [[가상 예시] AI 운영 에이전트 웹서비스 해커톤 (개발)](https://na1711950-stack.github.io/daconUX/api/competitions/dacon__990002/llms.md): [DACON] 실시간 FAQ 0건 · 공고 보충 0건
- [[가상 예시] 공공 데이터 활용 서비스 기획 해커톤 (아이디어)](https://na1711950-stack.github.io/daconUX/api/competitions/daker__demo-idea-1/llms.md): [DAKER] 실시간 FAQ 0건 · 공고 보충 0건
