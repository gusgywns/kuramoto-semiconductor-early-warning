반도체 업종 Kuramoto 오더 파라미터의 분산을 이용한 랠리 붕괴 조기경보 지수와 위상 동기화 모형
============================================================

2026 경희대학교 응용수학과 인공지능 빅데이터 챌린지 (심화 부문) 출품작
저자: 현효준 (응용수학과)


1. 폴더 구성
------------------------------------------------------------

보고서_Kuramoto_랠리붕괴_조기경보.pdf
    보고서 (10쪽)

report\main.tex
    보고서 원본 (XeLaTeX + kotex)
    numbers.tex, numbers30.tex, *_table.tex 는 코드가 자동 생성한 숫자와 표

figures\rep_*.pdf
    보고서 그림 1~6
    (code\10_var30_assets.py, code\12_sec2_assets.py 가 생성)

code\
    분석 코드 (Python 3.11)

code\config.yaml
    결과를 보기 전에 고정한 분석 설정
    맨 위 changelog 항목에 이후 변경 내용과 사유를 기록

data\prices_adjclose.csv
    yfinance 수정종가 (2016-01-01 ~ 2026-11-17)
    출처와 받은 시각은 data\prices_meta.json

data\aij_table.csv
    모델에 들어간 거래처 매출 비중 a_ij (버전별 값, 출처 URL, 위치, 인용)

data\aij_review.csv
    SEC 공시에서 수집한 원자료 전체와 모델 반영 여부, 사유

data\edgar\
    회사별 수집 원자료 (aij_<티커>.csv) 와 독립 검증본 (aij_<티커>_verified.csv)

※ results\ 폴더(중간 결과 CSV/JSON)는 아래 코드를 실행하면 생성됩니다.


2. 실행 순서 (code 폴더에서 아래 순서대로 실행)
------------------------------------------------------------

python 01_download_prices.py      주가 다운로드 (data\prices_adjclose.csv)
python 02_phases.py               위상 θ_i(t), 오더 파라미터 r(t) 계산
python 03_main_analysis.py        랠리 붕괴 사건 탐지, 사건 연구, 경보
python 04_build_aij.py            공시 원자료 → a_ij 표
python 05_coupling.py             결합 강도 K_I, K_S, K_E 추정 + 부트스트랩 + 대조군
python 07_var60_detail.py         Var60 상세 (이전 판 분석)
python 08_leak_test.py            미래 정보 누수 시험
python 06_report_assets.py        결과 → report\numbers.tex
python 09_explore_var_window.py   분산 창 10/20/30/40/60일 비교 (탐색)
python 10_var30_assets.py         보고서용 Var30 결과, 표, 그림
                                  (report\numbers30.tex, figures\rep_*.pdf)
python 12_sec2_assets.py          2장 그림(rep_definition.pdf)과 표 2 (10번 뒤에 실행)
python 11_filings_list.py         검토한 공시 목록 (results\filings_reviewed.csv)

보고서 검토 단계에서 추가한 분석 (위 순서대로 실행한 뒤):
python 15_common_factor.py        SOX 성분·업종 평균을 뺀 수익률로 위상·r·V 재계산, SOX 위상 고정 정도 (3.3절)
python 16_mechanism.py            r 급락일의 SOX 대역 진폭·연결 강도·개별 소음 (3.3절, 4장)
python 17_hub_coupling.py         SOX 허브 결합 K_H, 같은 날 공통 구동 c 추정 (3.3절)
python 18_alarm_persistence.py    경보 2~10일 연속 기준, 원형 이동 검정 (표 2)
python 19_sensitivity.py          경보 기준 기간, 랠리·붕괴 기준 민감도 (부록 표 5)
python 20_hit_window.py           경보 적중 창 길이(고점 전 10~60거래일)별 적중·검정 (2.6절)
python 21_model_compare.py        모형 A(거래처 상호 결합)·모형 B(SOX 공통 구동) 시뮬레이션과 비교 (3장, 표 3, 그림 4)
                                  (code\simcore.py 의 모형 A 시뮬레이션 함수를 사용)


3. 필요 패키지
------------------------------------------------------------

numpy, scipy, pandas, matplotlib, yfinance, pyyaml, requests, beautifulsoup4, lxml

설치 예:  pip install numpy scipy pandas matplotlib yfinance pyyaml requests beautifulsoup4 lxml

code\edgar_tools.py 는 SEC EDGAR 공시 조회 도구입니다 (a_ij 수집에 사용).


4. 보고서 PDF 다시 만들기
------------------------------------------------------------

report 폴더에서  xelatex main.tex  를 두 번 실행합니다.
