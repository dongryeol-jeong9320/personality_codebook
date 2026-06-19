# Personality VQ 개발 통합 문서

이 문서는 `personality_codebook`에서 Big Five/OCEAN 5D 점수를 이산
personality code로 양자화하는 **Personality VQ 모델**을 개발하기 위한 단일 기준서다.
현재 범위는 Personality VQ 단독 개발이다. 다른 생성 모델과의 통합은 이 문서의
범위에서 제외한다.

## 1. 목표

목표는 Seamless Interaction 참가자별 Big Five 점수에서 해석 가능한 personality
codebook을 학습하는 것이다.

```text
Input:
  - Big Five/OCEAN 5D score

Personality VQ output:
  - archetype_idx: discrete personality code id
  - z_discrete: codebook embedding
  - z_continuous: within-code residual
  - z_personality: final personality condition vector
```

핵심 원칙:

- Personality VQ의 입력은 Big Five 5D뿐이다.
- 이 문서는 외부 시계열/멀티모달 조건을 다루지 않는다.
- Personality VQ v1은 단일 화자 personality만 다룬다. 타인 정보나 관계 정보는
  codebook 입력에서 제외한다.
- 첫 구현 목표는 `participants.csv`만으로 재현 가능한 codebook 학습/평가 파이프라인이다.

## 2. 데이터 계약

원천 파일은 `personality_codebook/data/participants.csv`다.

```text
extraversion_raw, agreeableness_raw, conscientiousness_raw,
neuroticism_raw, openness_raw, vendor_id, participant_id
```

현재 파일 기준:

| 항목 | 값 |
|---|---:|
| participant rows | 4,284 |
| valid Big Five rows | 2,347 |
| missing / undisclosed rows | 1,937 |
| unique `(vendor_id, participant_id)` keys | 4,284 |
| feature dim | 5 |
| raw score range | `[1, 5]` |
| trait order | `E, A, C, N, O` |
| lookup key | `(vendor_id, participant_id)` |

값 처리 규칙:

- `Undisclosed` 또는 빈 값은 VQ 학습에서 제외한다.
- Runtime fallback과 다르게, Personality VQ 학습에서는 neutral
  `[3, 3, 3, 3, 3]`를 학습 샘플로 넣지 않는다. 중립 대체값을 넣으면 실제 중간 성향과
  missing label이 섞여 codebook이 오염된다.
- 모델에 저장할 metadata에는 `vendor_id`, `participant_id`, raw score, transformed
  score, assigned code id를 함께 남긴다.

데이터 진단에서 반드시 확인할 분포 리스크:

- 외향성(E), 우호성(A), 성실성(C), 개방성(O)은 좌편향이고, 신경성(N)은 우편향이다.
  현 표본 측정값: `skew(E)=-0.31`, `skew(A)=-0.44`, `skew(C)=-0.36`, `skew(N)=+0.36`,
  `skew(O)=-0.61`. 편향 강도는 모두 **중간 수준**이며 |skew| ≤ 0.61이다.
- 더 큰 실질 리스크는 **천장/바닥 동률 mass**이다. 특히 O는 raw `≥4.5`가 표본의
  37.8%, raw `==5.0`이 6.3%를 차지하면서 해당 영역의 unique raw 값이 8개뿐이다.
  A도 `≥4.5`가 21.4%, C는 22.5%, N은 `≤2.0`이 31.7%이다.
- valid 표본은 약 2천 개 규모이므로 하위/상위 1% 극단 영역은 매우 희소하다(약 23명).
- 전처리 없이 VQ를 적용하면 code가 밀집 영역에 몰리고, 양극단 personality code가
  죽는 codebook collapse가 발생할 수 있다. 다만 K-Means baseline 실험에서는 K=32
  기준 raw `[1, 5]`에 단순 z-score만 적용해도 32/32 active codes가 유지되어, 이
  데이터셋·K 범위에서는 collapse가 자동으로 일어나지 않는다는 점도 확인되었다.

## 3. 전처리

### 3.1 학습용 입력 공간

Personality VQ의 기본 입력은 raw `[1, 5]` 점수를 바로 쓰지 않고, 아래 순서로 변환한다.

```text
valid Big Five raw [1, 5]
  -> StandardScaler (trait별 평균/표준편차 표준화)
  -> optional tiny Gaussian noise during training
```

**기본 변환은 StandardScaler(z-score)** 이다. 이 데이터셋에서 z-score를 기본으로 두는 이유:

- 편향 강도가 중간 수준(|skew| ≤ 0.61)이고 K-Means K=32 baseline에서 z-score만으로도
  active codes 32/32, perplexity 약 29.5가 확보되어 collapse가 발생하지 않았다.
- z-score는 거리 정보를 100% 보존하므로 `z_continuous` residual의 의미가 일관되고,
  inverse는 `raw = z * σ + μ`로 deterministic하며 동률 처리 같은 edge case가 없다.
- "Openness가 평균적으로 높다", "Neuroticism이 평균적으로 낮다"는 분포의 사실 자체가
  codebook이 학습해야 할 신호다. QuantileTransformer는 trait별 marginal을 정규형으로
  강제하면서 이 사실을 marginal에서 지운다.
- raw `[1, 5]` 양 끝이 평균에서 비대칭 거리에 있으므로 z 범위도 trait별로 비대칭하다.
  예: `O`는 raw=1이 약 z=-5.5, raw=5가 약 z=+1.4. 이는 분포 사실이므로 모델에 그대로
  전달하고, code centroid 해석 시 trait별 부호 비교는 raw centroid 표를 우선 본다.

설정:

```python
StandardScaler()  # trait별 mean/std
```

저장 시 `mean_`, `scale_`, `trait_order`를 함께 직렬화한다.

**Fallback 변환.** Phase A audit 또는 VQ 학습 결과에서 다음 중 하나라도 발생하면
PowerTransformer 또는 QuantileTransformer로 교체한다.

- VQ 학습 후 epoch 평균 `min code usage < 1%`가 안정적으로 회복되지 않는다.
- raw centroid 표에서 minority personality region에 code가 0개다(예: `N ≤ 2.0`이면서
  `E ≤ 3.0`인 영역에 어떤 centroid도 배치되지 않는다).
- active code 비율이 K의 80% 미만으로 떨어진다.

Fallback 우선순위:

1. `PowerTransformer(method="yeo-johnson", standardize=True)` — 중간 강도 skew를
   부드럽게 완화하고 거리·동률 구조를 보존한다.
2. `QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, n_valid), random_state=42)` —
   marginal을 강제로 정규형으로 맞추되, ceiling 동률을 가짜 극단 z=±3으로 부풀려
   해석 가능성을 해치므로 collapse가 PT로도 풀리지 않을 때만 쓴다. 사용 시 transformed
   값은 `[-3, 3]`로 clipping한다.

필수 저장물:

```text
artifacts/personality_vq/preprocessor.pkl
artifacts/personality_vq/preprocess_stats.json
```

`preprocessor.pkl`은 inference에서 같은 변환을 재사용하기 위해 반드시 checkpoint와 함께
버전 관리한다. `preprocess_stats.json`에는 선택된 변환의 종류와 fallback 적용 사유를
함께 기록한다.

### 3.2 노이즈 증강

학습 중에만 transformed score에 작은 Gaussian noise를 더한다.

| 항목 | 기본값 |
|---|---:|
| noise std | `0.02` |
| max noise std | `0.05` |
| 적용 위치 | 표준화(또는 fallback 변환) 이후 |
| inference 적용 | no |

노이즈는 sparse extreme 영역을 smoothing하기 위한 것이다. raw score에 직접 noise를 넣지
않는다.

정적 증강을 쓰는 K-Means baseline에서는 valid transformed 데이터를 5~10배 복제한 뒤
각 복제본에 같은 범위의 noise를 더한다. VQ 학습에서는 epoch마다 새 noise를 샘플링하는
dynamic augmentation을 사용한다.

## 4. 모델 정의

최종 모델은 **Discrete-Continuous Hybrid Personality Encoder**다.

```text
Big Five 5D (transformed)
  |
  |-- discrete path
  |     MLP encoder -> VQ codebook -> z_discrete
  |
  |-- continuous path
        MLP residual -> norm-limited z_continuous

z_personality = z_discrete + alpha_residual * z_continuous
```

### 4.1 PersonalityVQ

역할:

- transformed Big Five `[B, 5]`를 latent `[B, d_code]`로 encode한다.
- nearest codebook entry로 quantize한다.
- straight-through estimator로 encoder gradient를 보존한다.
- EMA 또는 gradient VQ 중 하나를 사용하되, v1은 EMA를 기본으로 한다.
- decoder head로 Big Five transformed score를 복원해 code가 personality 정보를 잃지
  않게 한다.

권장 기본값:

| 파라미터 | 값 |
|---|---:|
| input dim | 5 |
| code dim | 16 |
| hidden dim | 64 |
| codebook size K | 32 |
| commitment beta | 0.25 |
| EMA decay | 0.99 |
| dead code threshold | epoch usage `< 1%` |

K 선택:

- v1 개발 기본값은 `K=32`로 둔다. 약 2천 개 valid 표본에서 성격 조합 다양성을
  확보하면서도 codebook collapse 리스크를 관리하기 위한 보수적 시작점이다.
- K-Means baseline은 `K ∈ {32, 64, 128}`를 비교하고 silhouette, usage, inverse
  centroid 해석 가능성을 함께 본다.
- VQ 학습 ablation은 `K ∈ {16, 32, 64, 128}`를 비교한다. `K=128`에서 dead code가
  반복되면 `K=32` 또는 `K=64`를 우선 사용한다.

출력 계약:

```python
{
    "z": Tensor,                  # [B, d_code], straight-through quantized
    "z_e": Tensor,                # [B, d_code], encoder output
    "z_q": Tensor,                # [B, d_code], detached code vector
    "indices": LongTensor,        # [B]
    "commitment_loss": Tensor,    # scalar
    "vq_loss": Tensor,            # scalar, EMA mode이면 0 가능
    "recon": Tensor,              # [B, 5], transformed Big Five reconstruction
    "usage": Tensor,              # [K], batch usage count
}
```

### 4.2 PersonalityContinuous

역할:

- 같은 discrete code 내부의 미세한 개인차를 표현한다.
- continuous residual이 codebook 의미를 덮어쓰지 않도록 norm을 제한한다.

권장값:

| 파라미터 | 값 |
|---|---:|
| residual dim | 16 |
| max norm | 0.3 |
| alpha_residual | 0.3 |

### 4.3 PersonalityEncoder

Generator가 직접 사용할 wrapper다.

```python
z_personality, info = personality_encoder(big5_transformed)
```

`info`에는 `indices`, `z_discrete`, `z_continuous`, `recon`, `usage`를 넣어 학습 로그와
추론 제어에 사용한다.

## 5. 손실 함수

Personality VQ 단독 학습 loss:

```text
L_total =
    L_recon
  + lambda_commit * L_commit
  + lambda_vq     * L_vq
  + lambda_div    * L_diversity
  + lambda_usage  * L_usage_balance
```

| Loss | 목적 | 기본값 |
|---|---|---:|
| `L_recon` | transformed Big Five 복원 | `1.0` |
| `L_commit` | encoder가 선택 code에 붙도록 유도 | `0.25` |
| `L_vq` | non-EMA VQ codebook loss | `1.0` 또는 EMA면 `0` |
| `L_diversity` | code vectors 간 최소 거리 확보 | `0.01` |
| `L_usage_balance` | code 사용률 collapse 방지 | `0.01` |

`L_recon`은 Big Five를 예측하기 위한 목적이 아니라, code가 personality 정보를 잃지 않게
하는 보존 항이다.

## 6. Codebook Collapse 대응

필수 모니터링:

| Metric | 목표 |
|---|---|
| active codes | `K`의 80% 이상 |
| min usage | epoch 기준 1% 이상 |
| perplexity | `K`의 50% 이상 |
| recon MSE | transformed space에서 안정적으로 감소 |
| inverse centroid coverage | raw `[1, 5]` 공간의 극단 영역 포함 |

대응 전략:

- EMA update를 기본으로 사용한다.
- epoch usage가 threshold 미만인 dead code는 최근 batch의 high-error sample latent로
  reset한다.
- 기본 표준화(z-score)에서 dense trait 영역으로 code가 몰리거나 minority region이
  비면 §3.1의 fallback 순서(PowerTransformer → QuantileTransformer)로 입력 공간을 교체한다.
- batch sampler는 trait quartile coverage를 보장한다.
- `K=32` 이상에서 collapse가 반복되면 K를 줄인다.

## 7. 학습 절차

### Phase A. 데이터 진단

출력:

```text
artifacts/personality_vq/data_audit.json
artifacts/personality_vq/trait_histograms.png
artifacts/personality_vq/valid_rows.csv
```

확인할 내용:

- valid participant 수
- trait별 raw 분포
- trait별 skew / multimodality / ceiling effect / 동률 mass 비율
- 후보 변환별(StandardScaler, PowerTransformer(Yeo-Johnson), QuantileTransformer normal)
  transformed 분포 평균/분산/skew/kurtosis 및 |z|>2 비율
- 후보 변환별 K-Means K∈{32, 64} baseline의 active code 수, min usage, perplexity,
  silhouette, raw inverse centroid의 extreme region 커버
- vendor별 sample 수
- duplicated `(vendor_id, participant_id)` 여부

audit에서 §3.1의 기본 변환(StandardScaler) 사용이 §3.1의 fallback 조건을 만족하지
않는지를 명시적으로 판정해 `data_audit.json`에 기록한다.

### Phase B. K-Means baseline

목적은 VQ 개발 전 sanity baseline을 만드는 것이다.

```text
Standardized Big Five (§3.1 기본: StandardScaler; collapse 시 PT/QT로 교체)
  -> static Gaussian-noise augmentation, 5~10 copies
  -> KMeans(K in {32, 64, 128})
  -> silhouette / usage / inverse centroids 비교
```

K-Means 결과는 빠른 정적 VQ baseline이며, VQ codebook 초기화에도 사용할 수 있다.
최종 K는 silhouette 점수만으로 결정하지 않는다. code usage가 지나치게 불균형하거나
inverse centroid가 해석 불가능하면 더 작은 K를 선택한다.

```text
artifacts/personality_vq/kmeans_k32.pkl
artifacts/personality_vq/kmeans_report.json
```

### Phase C. Personality VQ pretraining

학습 데이터:

- valid Big Five rows only
- transformed 5D
- dynamic Gaussian noise

추천 schedule:

| 항목 | 값 |
|---|---:|
| epochs | 200 |
| batch size | 256 |
| optimizer | AdamW |
| learning rate | `1e-3` |
| weight decay | `1e-4` |
| early stopping | validation recon + usage |

Checkpoint:

```text
checkpoints/personality_vq/latest.pt
checkpoints/personality_vq/best.pt
```

Checkpoint에는 반드시 아래를 포함한다.

```python
{
    "model": state_dict,
    "config": dict,
    "preprocessor": serialized_or_path,
    "trait_order": ["E", "A", "C", "N", "O"],
    "codebook_inverse_raw": Tensor,   # [K, 5], raw score centroids
    "code_usage": Tensor,             # [K]
}
```

### Phase D. 코드북 후처리 및 해석

학습이 끝나면 codebook vector를 사람이 해석 가능한 raw Big Five 점수로 되돌린다.

```text
codebook vectors in transformed space
  -> optional decoder reconstruction head
  -> preprocessor.inverse_transform(...)
  -> raw Big Five centroids in [1, 5]
  -> codebook_table.csv
```

해석 규칙:

1. 각 code의 transformed centroid를 추출한다.
2. 학습 때 저장한 preprocessor로 `inverse_transform()`을 적용한다.
3. 복원된 raw `[E, A, C, N, O]` 값이 `[1, 5]` 범위 안에 있는지 확인한다.
4. 사용률과 raw centroid를 함께 보고 짧은 해석 라벨을 붙인다.

예시:

```text
code #07 raw centroid:
  E=4.50, A=4.20, C=4.10, N=1.80, O=4.60
short_label:
  resilient_high_social
```

라벨은 모델 학습에는 쓰지 않는다. 평가 리포트와 codebook 해석용 metadata로만 사용한다.

## 8. 추론 제어

일반 추론:

```text
Big Five -> preprocessor -> PersonalityEncoder -> code id + z_personality
```

강제 code 지정:

```text
forced_code_id = 3
z_personality = codebook[forced_code_id]
```

code interpolation:

```text
z = (1 - alpha) * codebook[i] + alpha * codebook[j]
```

주의:

- VQ는 본질적으로 discrete이므로 interpolation은 분석/데모 용도로만 둔다.
- 서비스/실험에서 명확한 제어를 원하면 `forced_code_id`를 사용한다.

## 9. 평가

### 9.1 Personality VQ 단독 평가

| Metric | 기준 |
|---|---|
| recon MSE | transformed/normalized 양쪽 모두 보고 |
| active code ratio | 80% 이상 |
| usage entropy/perplexity | collapse 여부 |
| silhouette | K-Means baseline과 비교 |
| inverse centroids | raw `[1, 5]` 공간에서 해석 가능해야 함 |
| trait quartile coverage | 각 code가 어느 quartile을 담당하는지 확인 |

필수 산출물:

```text
reports/personality_vq/eval.json
reports/personality_vq/codebook_table.csv
reports/personality_vq/code_usage.png
reports/personality_vq/raw_centroids.png
```

`codebook_table.csv` 예시:

```text
code_id,E,A,C,N,O,usage,short_label
0,4.50,4.20,4.10,1.80,4.60,0.12,resilient_high_social
```

## 10. 구현 파일 계획

`personality_codebook` 내부에 먼저 독립 구현한다.

모든 Python 모듈은 `src/` 아래에 둔다. `pyproject.toml` 의 pixi activation env 가
`PYTHONPATH=$PIXI_PROJECT_ROOT/src` 를 설정한다.

| 파일 | 역할 |
|---|---|
| `src/datasets/personality_dataset.py` | participants.csv 로딩, valid filtering, transform 적용 |
| `src/models/personality_vq.py` | `PersonalityVQ`, `PersonalityContinuous`, `PersonalityEncoder` |
| `src/preprocess/fit_preprocessor.py` | preprocessor fit·save (standard / power / quantile) |
| `src/scripts/train_personality_vq.py` | VQ pretraining |
| `src/eval/visualize_codebook.py` | codebook t-SNE 시각화 + raw centroid 표 |
| `src/eval/compare_kmeans.py` | K-Means baseline 과의 정량/정성 비교 |
| `configs/personality_vq.yaml` | 학습 config |
| `src/tests/test_personality_vq.py` | shape, quantize, dead reset 테스트 |

## 11. 테스트 기준

단위 테스트:

- `participants.csv`에서 `Undisclosed` row가 학습 샘플에서 제외되는지 확인한다.
- dataset item shape가 `[5]`인지 확인한다.
- `PersonalityVQ.forward()` 출력 shape가 계약과 일치하는지 확인한다.
- quantized output에 NaN이 없는지 확인한다.
- dead code reset 후 codebook weight에 NaN/Inf가 없는지 확인한다.
- saved preprocessor를 reload했을 때 동일 raw input이 동일 transformed output을 내는지 확인한다.

스모크 테스트:

```bash
pixi run python -m preprocess.fit_preprocessor \
  --participants data/participants.csv \
  --output artifacts/personality_vq/preprocessor.pkl \
  --transform standard

pixi run python -m scripts.train_personality_vq \
  --config configs/personality_vq.yaml \
  --max_steps 10

pixi run python -m eval.visualize_codebook \
  --checkpoint checkpoints/personality_vq/best.pt \
  --participants data/participants.csv \
  --preprocessor artifacts/personality_vq/preprocessor.pkl \
  --output_dir reports/personality_vq/tsne

pixi run python -m eval.compare_kmeans \
  --checkpoint checkpoints/personality_vq/best.pt \
  --participants data/participants.csv \
  --preprocessor artifacts/personality_vq/preprocessor.pkl \
  --output_dir reports/personality_vq/kmeans
```

## 12. 리스크와 대응

| 리스크 | 원인 | 대응 |
|---|---|---|
| codebook collapse | skewed Big Five 분포, 작은 5D 데이터 | 기본 z-score → 필요 시 PT/QT fallback, usage loss, dead reset |
| missing label 오염 | `Undisclosed`를 neutral로 학습 | VQ 학습에서는 missing 제외 |
| code 해석 불가 | K가 너무 크거나 VQ가 recon만 최적화 | inverse centroid table, K ablation |
| 전처리 재현성 깨짐 | 학습/평가/inference 변환 불일치 | 선택된 변환과 통계를 checkpoint와 함께 저장 |

## 13. 결정 사항

확정:

- Personality VQ 입력은 Big Five 5D다.
- 학습에는 valid participant만 사용한다.
- 기본 전처리는 trait별 StandardScaler(z-score)다. PowerTransformer(Yeo-Johnson)와
  QuantileTransformer(normal)는 §3.1의 fallback 조건을 만족할 때만 사용한다.
- 현재 범위는 Personality VQ 단독 개발이다.

보류:

- 최종 K는 K-Means `{32, 64, 128}` baseline과 VQ `{16, 32, 64, 128}` ablation으로
  결정한다. 개발 기본값은 `32`.
- code 해석 라벨은 실제 K-Means/VQ centroid가 생성된 뒤 raw centroid 기준으로 붙인다.
- 기본 z-score가 §3.1의 fallback 조건을 트리거하지 않는지 Phase A audit에서 확인한 뒤
  최종 변환을 확정한다.

## 14. 개발 순서

1. `participants.csv` audit script를 작성해 valid rows와 trait 분포, 후보 변환 비교
   결과를 고정한다.
2. 기본 변환(StandardScaler) preprocessor를 fit/save/reload한다. PT/QT는 동일한
   인터페이스로 fallback 가능하도록 구현해 둔다.
3. 정적 Gaussian-noise 증강을 적용한 K-Means baseline을 만들고 K 후보별
   usage/silhouette/raw centroid를 비교한다. §3.1 fallback 조건이 트리거되면
   변환을 교체하고 baseline을 갱신한다.
4. `PersonalityVQ`와 `PersonalityEncoder`를 구현한다.
5. VQ pretraining script와 config를 작성한다.
6. `inverse_transform()` 기반 `codebook_table.csv`와 usage report를 생성한다.

최종 목표는 단순 reconstruction이 아니라, **해석 가능한 personality code를 안정적으로
사용하는 codebook을 만드는 것**이다.

핵심 요약:

> 약 2천 개의 중간 강도로 치우친 Big Five 점수는 trait별 StandardScaler(z-score)로
> 표준화하는 것을 기본으로 하고, `0.02~0.05` 수준의 작은 Gaussian noise를 더해
> 학습한다. K=32 K-Means baseline에서 z-score만으로 active codes 32/32가 확보되어
> 추가 변환의 명분이 없다. PowerTransformer(Yeo-Johnson)와 QuantileTransformer(normal)는
> §3.1의 fallback 조건(usage 회복 실패, minority region 미커버, active code 비율 < 80%)이
> 트리거될 때만 이 순서로 적용한다. K-Means는 정적 증강 baseline으로, VQ는 동적
> 증강과 dead-code reset을 갖춘 최종 codebook으로 사용한다. 학습 후에는 반드시
> `inverse_transform()`(또는 `raw = z * σ + μ`)으로 code centroid를 raw `[1, 5]`
> Big Five 점수로 복원해 해석 가능성을 검증한다.
