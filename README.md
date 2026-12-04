# 반도체 업종 Kuramoto 오더 파라미터의 분산을 이용한 랠리 붕괴 조기경보 지수와 위상 동기화 모형

2026 경희대학교 응용수학과 인공지능 빅데이터 챌린지 (심화 부문) 출품작 · 현효준 (응용수학과)

📄 보고서: [`보고서_Kuramoto_랠리붕괴_조기경보.pdf`](보고서_Kuramoto_랠리붕괴_조기경보.pdf) (10쪽)

## 요약

- 미국 반도체 30개 종목의 일간 수익률에서 5~20거래일 대역 위상 θ_i(t)를 인과적 Hilbert 변환(ecHT)으로 구하고,
  Kuramoto 오더 파라미터 r(t)의 30거래일 이동분산 **V = Var30[r]** 를 조기경보 지수로 제안한다.
- 랠리 붕괴(저점 대비 +30% 뒤 고점 대비 −15%) 고점 전 20거래일의 V는 무작위 날짜보다 **23% 높고 (p = 0.047)**,
  경보(직전 252일 90% 분위수 초과)는 고점 전 60거래일 안에 **7/8 적중 (이항 p = 0.039)** 했다.
- 공시 기반 거래처 결합(모형 A, 식 11)의 결합 강도는 거의 0이고, 동기화는 **SOX 지수를 중심으로 한 star형 공통 구동(모형 B)** 으로 설명된다.
  SOX 성분을 빼면 평균 r이 0.71 → 0.25로 떨어지고 V 신호도 사라진다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `보고서_Kuramoto_랠리붕괴_조기경보.pdf` | 보고서 |
| `report/` | 보고서 LaTeX 원본 (XeLaTeX + kotex). `numbers*.tex`, `*_table.tex`는 코드가 생성 |
| `code/` | 보고서 분석 코드 (실행 순서는 [`README.txt`](README.txt)) |
| `figures/` | 보고서 그림 |
| `data/` | SEC 공시에서 수집한 거래처 매출 비중 a_ij (`aij_table.csv`, `aij_review.csv`, `edgar/`) |
| `analysis/` | 보고서 이후 추가 분석: 위상 시뮬레이션, 모형 A·B 비교, 공통 성분 제거, 다른 테마 적용 ([`analysis/README.txt`](analysis/README.txt)) |

## 실행

```bash
pip install numpy scipy pandas matplotlib yfinance pyyaml requests beautifulsoup4 lxml
cd code
python 01_download_prices.py   # data/prices_adjclose.csv 생성
python 02_phases.py
python 03_main_analysis.py
# 이후 순서는 README.txt 참고
```

**주가 데이터는 저장소에 포함하지 않았다.** `01_download_prices.py`가 yfinance로 다시 받는다.
받는 시점에 따라 수정종가가 조금 달라질 수 있어 결과 숫자가 보고서와 약간 다를 수 있다.

`analysis/` 코드를 돌리려면 위에서 만든 `data/prices_adjclose.csv`를 `analysis/data/`에 복사한다.

## 다른 테마 적용 (`analysis/code/22_theme_scan.py`)

같은 지수를 미국·한국 4개 테마(2차전지, 바이오, 방산, 태양광·신재생)에 적용했다.
테마 주가는 실행할 때 내려받는다 (`--top10`: 테마별 시가총액 상위 10개, 시가총액은 `analysis/data/themes/marketcap.json`).

| 시장 | 테마 | 적중 (전체 목록) | 적중 (시총 상위 10) | 우연 기준 |
|---|---|---|---|---|
| 미국 | 2차전지·리튬 | 3/5 | 3/5 | 약 50% |
| 미국 | 바이오 | 4/7 | 4/7 | 약 55% |
| 미국 | 방산 | 6/6 (p 0.049) | 4/6 | 약 60% |
| 미국 | 태양광·신재생 | 6/9 | 6/9 | 약 55% |
| 한국 | 2차전지 | 5/13 | 8/12 | 약 50% |
| 한국 | 바이오 | 3/7 | 5/8 | 약 55~60% |
| 한국 | 방산 | 4/11 | 3/10 | 약 55% |
| 한국 | 태양광·신재생 | 5/9 | 7/10 | 약 60~75% |

반도체에서 보인 신호는 다른 테마에서 일관되게 나타나지 않았다. 종목 목록은 저자가 고른 현재 상장 종목이라 생존 편향이 있다.

## 생성형 AI 사용

분석 코드 작성, 시뮬레이션, 보고서 초안 작성에 Claude(Anthropic)를 사용했다. 자세한 내역은 보고서의 "AI 사용 내역"에 있다.
