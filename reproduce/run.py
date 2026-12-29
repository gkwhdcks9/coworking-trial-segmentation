"""신청과 태그 정제는 팀 셀 14, 25, 27~28, 군집 비교는 92~93에서 발췌."""
import pandas as pd
import numpy as np


def clean(register, access):
    # [1] 신청일을 날짜형으로 변환
    register['trial_date'] = pd.to_datetime(register['trial_date'])
    print('[1] 날짜 변환 완료')
    print(register['trial_date'].dtype)
    print()

    # [2] 완전중복 제거 (같은 유저가 같은 날 신청한 기록이 두 번 저장된 경우)
    print('[2] 완전중복 제거')

    before = len(register)
    register = register.drop_duplicates()
    after = len(register)

    print('제거 전 :', before, '행')
    print('제거 후 :', after, '행')
    print('제거    :', before - after, '행')
    print()

    # [3] 남은 중복 확인 (같은 유저가 다른 날짜에 재신청한 경우)
    print('[3] 재신청 확인')
    print('전체 행 :', len(register), '행')
    print('유저 수 :', register['user_uuid'].nunique(), '명')
    print('차이    :', len(register) - register['user_uuid'].nunique(), '명이 재신청')
    print()

    # [4] 재신청자는 가장 최신 신청 건만 남긴다
    register = register.sort_values('trial_date')
    register = register.drop_duplicates('user_uuid', keep='last')
    register = register.reset_index(drop=True)

    print('[4] 재신청 정리 후')
    print('전체 행 :', len(register), '행')
    print('유저 수 :', register['user_uuid'].nunique(), '명')
    print()

    # [5] 최종본
    register_clear = register.copy()
    print('register_clear :', len(register_clear), '행')

    # [3] 중복태그 - 직전 기록과 비교할 준비

    # 같은 사람, 같은 지점끼리 묶어서 시간순으로 정렬
    access = access.sort_values(['user_uuid', 'site_id', 'cdate'])
    access = access.reset_index(drop=True)

    # 직전 기록의 방향과 시각을 옆 컬럼으로 가져오기
    access['prev_checkin'] = access.groupby(['user_uuid', 'site_id'])['checkin'].shift(1)
    access['prev_cdate'] = access.groupby(['user_uuid', 'site_id'])['cdate'].shift(1)

    # 직전 기록과의 시간 차이 (초)
    access['gap_sec'] = (access['cdate'] - access['prev_cdate']).dt.total_seconds()

    같은방향 = access['checkin'] == access['prev_checkin']
    # [5] 중복 태그 제거
    print('[5] 중복 태그 제거')

    중복태그 = 같은방향 & (access['gap_sec'] <= 2)

    before = len(access)
    access = access[~중복태그]
    access = access.reset_index(drop=True)
    after = len(access)

    print('제거 전 :', before, '행')
    print('제거 후 :', after, '행')
    print('제거    :', before - after, '행')
    return register_clear, access


def evaluate(feature):
    # 3-1. 모델링 피처 선택 및 표준화

    from sklearn.preprocessing import StandardScaler

    model_features = [
        'total_stay_time',
        'morning_ratio',
        'night_ratio',
        'stay_ratio',
        'weekday_only',
        'weekend_only'
    ]

    X = feature[model_features].copy()

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_scaled = pd.DataFrame(
        X_scaled,
        columns=model_features,
        index=feature.index
    )
    # 5-2. k별 K-Means 평가지표 계산

    from sklearn.cluster import KMeans
    from sklearn.metrics import (
        silhouette_score,
        davies_bouldin_score,
        calinski_harabasz_score
    )

    results = []

    for k in range(2, 11):

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=20
        )

        labels = kmeans.fit_predict(X_scaled)

        results.append({
            'k': k,
            'inertia': kmeans.inertia_,
            'silhouette': silhouette_score(X_scaled, labels),
            'davies_bouldin': davies_bouldin_score(X_scaled, labels),
            'calinski_harabasz': calinski_harabasz_score(X_scaled, labels)
        })

    k_result = pd.DataFrame(results)
    return k_result

# 합성 경계 테스트. 같은 시각의 다른 방향과 다른 지점은 보존한다.
register = pd.DataFrame({"user_uuid": [1, 1, 1], "trial_date": ["2000-01-01"]*2 + ["2000-01-02"]})
access = pd.DataFrame({"user_uuid": [1]*5, "site_id": [1,1,1,1,2],
                       "checkin": [1,1,1,2,2], "cdate": pd.to_datetime([0,2,5,5,5], unit="s")})
reg, tags = clean(register, access)
assert reg.trial_date.iloc[0].day == 2 and len(tags) == 4
# 아래 합성 변수는 코드 동작 확인 전용이며 실제 군집 품질을 나타내지 않는다.
feature = pd.DataFrame(np.random.default_rng(42).random((40, 6)), columns=[
    "total_stay_time", "morning_ratio", "night_ratio", "stay_ratio", "weekday_only", "weekend_only"])
for col in ["weekday_only", "weekend_only"]:
    feature[col] = 0
import sys
if "--cluster" in sys.argv:
    assert evaluate(feature).k.tolist() == list(range(2, 11))
    print("합성 표본 K=2~10 실행 확인")
title = "합성 경계 테스트 · 출입 태그 (행)"
rows = [("정제 전", len(access)), ("정제 후", len(tags))]

# 이 실행에서 계산한 두 값만 같은 축에 표시한다.
from pathlib import Path

out = Path(__file__).parent
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="190" viewBox="0 0 760 190">',
       '<rect width="760" height="190" fill="#F1F6FB"/>',
       f'<g font-family="sans-serif" font-size="18" fill="#163454"><text x="24" y="36">{title}</text>']
for i, (label, value) in enumerate(rows):
    y = 62 + 56 * i
    width = 370 * value / max(v for _, v in rows)
    print(f"{label}: {value:,.2f}")
    svg.append(f'<text x="24" y="{y+22}">{label}</text>'
               f'<rect x="194" y="{y}" width="{width:.2f}" height="30" rx="4" fill="{["#567092", "#007A71"][i]}"/>'
               f'<text x="{210+width:.2f}" y="{y+22}">{value:,.2f}</text>')
(out / "comparison.svg").write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")
