# Mars MagNav Orbit Determination Bundle

재현 가능한 연구 패키지 구조:

- `src/magnav_od/`: 핵심 모델/궤도/분석 코드
- `scripts/run_study.py`: 전체 실험 실행
- `data/`: `mars_g110_coeffs.txt` (`n m g h`, nT)
- `results/`: 수치 결과 CSV
- `figures/`: 논문용 그림

## 실행 방법
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python scripts/run_study.py
```

## 수행 항목
- G110 구면조화 기반 Mars 자기장 평가기
- 250 km 극궤도 전파
- |B|, 수평 gradient, event-trigger window 계산
- `sigma_eff=[0.01, 0.1, 1, 5, 10]` nT 민감도
- Figure 5종 생성 + 결과 저장
