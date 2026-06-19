# Data Description

본 문서는 PersonalityCodebook 프로젝트에서 사용하는 raw annotation 파일과 그 의미를
정리한다. 정의는 `../DyaDiT/docs/datasets.md` 를 기반으로 한다.

## `participants.csv`

Seamless Interaction 데이터셋의 **참가자별 personality annotation** 파일이다.
Personality VQ codebook 의 입력 분포(Big Five 5D)를 정의하는 원천 데이터로 사용한다.

### 컬럼 스키마

```text
extraversion_raw, agreeableness_raw, conscientiousness_raw,
neuroticism_raw, openness_raw, vendor_id, participant_id
```

출처: `DyaDiT/docs/datasets.md:159-163`.

### 값 규약

- 원본 점수는 `[1, 5]` 범위의 실수이다.
- 모델 입력은 `(raw - 1.0) / 4.0` 로 `[0, 1]` 범위에 정규화한 값을 사용한다.
- 값이 `"Undisclosed"` 이거나 row 를 찾을 수 없으면 neutral raw `[3, 3, 3, 3, 3]`,
  정규화 `[0.5, 0.5, 0.5, 0.5, 0.5]` 로 처리하고 valid flag 를 `False` 로 둔다.

출처: `DyaDiT/docs/datasets.md:42-45, 172-173, 250-252, 322-326, 441-442`.

### Lookup 규칙

- 파일 stem 예시 `V02_S5148_I00000285_P5188` 에서 `vendor_id="02"`,
  `participant_id="5188"` 를 파싱한다.
- Lookup key 는 `(vendor_id, participant_id)` 튜플이다.
  같은 `participant_id` 가 여러 vendor 에 존재할 수 있어 vendor 를 반드시 포함한다.
- `vendor_id` 표기는 파일별로 다르다.
  - `participants.csv` 는 `03` 처럼 `V` 접두사 없이 저장.
  - `relationships.csv` 는 `V03` 처럼 저장.
  - 각 파일의 원본 형식을 유지하기 위해 별도 parser 를 둔다.

출처: `DyaDiT/docs/datasets.md:165-170, 322-326`.

### 통계

| 항목 | 값 |
|------|----|
| 고유 참가자 수 | 4,285 |
| 차원 | 5 (Big Five) |
| 정규화 후 범위 | `[0, 1]` |

Big Five 점수를 사분위(quartile) bin 으로 나눠 quota sampling 에 활용한 사례가
`DyaDiT/docs/dataset_diversity.md:12, 57` 에 기록되어 있다.

### DyaDiT 에서의 코드 사용

| 위치 | 설명 |
|------|------|
| `DyaDiT/dataset.py:523` | `SeamlessInteractionPairDataset` 기본 경로 `data_dir/participants.csv` |
| `participants_path` 인자 | 경로 override 가능 (`DyaDiT/docs/datasets.md:224-227`) |
| 반환 dict | `personality_self`, `personality_other` (normalized `[5]`), `personality_self_raw`, `personality_other_raw`, `personality_*_valid` (`DyaDiT/docs/datasets.md:414-419`) |
| 학습 conditioning | DyaDiT 는 생성 대상인 `other` speaker 의 personality 를 기본 조건으로 사용 (`DyaDiT/docs/datasets.md:248-250`) |

### 본 프로젝트(PersonalityCodebook) 관점

- 이 CSV 는 personality VQ codebook 학습의 **입력 분포 정의** 에 그대로 활용 가능하다.
- 4,285 명 × 5D Big Five (정규화 0–1) 가 codebook 이 양자화해야 할 raw personality
  공간이다.
- Codebook 평가 시 quartile bin 별 coverage / utilization 을 점검 지표로 사용할 수 있다.
