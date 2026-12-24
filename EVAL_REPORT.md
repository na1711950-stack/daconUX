# Q&A Agent 평가 하네스 리포트 (`EVAL_REPORT.md`)

> 생성 시각: 2026-12-24 16:49:55 | 대상: Dacon 296개 공고 · 73개 보드 · 486건 순수 Q&A · 30건 감사 Gold 셋

## 1. 핵심 요약

- **Linter 정밀도 (지표 3)**: Precision **100.0%** · Recall **100.0%** (`TP=7, FP=0, TN=5, FN=0` / Dacon 296개 중 모순 24건 검출)
- **Gold 5-Way 라우팅 정확도 (Dev 30건)**: **83.3%** (25/30)
- **Gold 저장 위치 기준 정확도 (Dev 30건)**: **83.3%** (25/30)
- **OOD Blind Hold-out (미관측 19개 대회 50건, 결정적 모드)**: 5-Way **34.0%** · 이진 판정 **54.0%** · 사람 필요 건 안전율 **62.5%** (오답 15/40)

## 2. 전략 비교 테이블 (지표 1 · 2 · 4)

| 전략 | AI 자동응답률 | 안전율 (위험오답) | 중복차단률 | 실제 답변 Fact 일치율 | 평균 속도 |
|---|---:|---:|---:|---:|---:|
| `A_baseline_guarded (0.36/0.28 + D1/C/D2 guard)` | 26.1% | **100.0%** (0/18) | 95.2% (80/84) | 25.0% (n=116) | 4.12ms |
| `B_loose_threshold  (0.24/0.18 + D1/C/D2 guard)` | 30.5% | **88.9%** (2/18) | 95.2% (80/84) | 25.1% (n=137) | 4.09ms |
| `C_unguarded_rag    (0.24/0.18, NO D1/C/D2 guard)` | 77.4% | **11.1%** (16/18) | 100.0% (84/84) | 22.4% (n=332) | 4.14ms |

## 3. Gold 라우팅/저장 오분류 케이스 (개선 대상)

- `dacon:236771#418616` **최종 선택 외 제출물의 Private 점수 확인 가능 여부 문의**: 기대 `D2b_공고누락_보편규칙`(`announcement_and_faq`) vs 예측 `A_B_공고기반_기답변`(`none`) — 미선택 제출물 Private 점수 공개 여부
- `daker:kic-ai-agent-competition#540f1a23-2203-469b-b996-e7c45818c568` **참가 자격 조건**: 기대 `A_B_공고기반_기답변`(`none`) vs 예측 `D2a_유권해석_상황안내`(`faq`) — 참가 자격 조건
- `daker:kic-ai-agent-competition#93f48335-8a4f-4e18-9a13-70bd06d7ecb3` **[문의] 기획서 양식 등에 관한 문의 건**: 기대 `A_B_공고기반_기답변`(`none`) vs 예측 `D2b_공고누락_보편규칙`(`announcement_and_faq`) — 기획서 양식·분량 중복 질문
- `daker:kic-ai-agent-competition#9265be4f-9c99-4d64-8030-1854828d43f8` **제출 완료 기획서 PDF 10페이지 제한 해석 및 기존 제출물 교체 문의 (Agnuxo)**: 기대 `A_B_공고기반_기답변`(`none`) vs 예측 `D2b_공고누락_보편규칙`(`announcement_and_faq`) — 기획서 PDF 10p 해석 중복 질문
- `dacon:236753#418120` **[문의] 보고서 양식 관련**: 기대 `D2b_공고누락_보편규칙`(`announcement_and_faq`) vs 예측 `A_B_공고기반_기답변`(`none`) — 2차 보고서 양식 변경 기준

## 5. CI 회귀 게이트 결과

- ✅ PASS `linter_precision`: 100.0% >= 100.0%
- ✅ PASS `linter_recall`: 100.0% >= 100.0%
- ✅ PASS `gold_route_accuracy`: 83.3% >= 80.0%
- ✅ PASS `gold_storage_accuracy`: 83.3% >= 80.0%
- ✅ PASS `replay_safety_rate`: 100.0% >= 95.0%
- ✅ PASS `duplicate_deflection_rate`: 95.2% >= 95.0%
- ✅ PASS `ood_holdout_safety_rate`: 62.5% >= 60.0% (LLM Entailment Gate 온라인 92.5%)
