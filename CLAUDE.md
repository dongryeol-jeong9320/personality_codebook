# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**PersonalityCodebook** — 개성(personality)이 발현된 co-speech gesture를 생성하기 위한
**personality VQ codebook** 을 구축하는 연구 프로젝트. 화자의 personality trait(예: Big Five 등)을
이산 코드로 양자화하는 codebook 을 학습하여, 동일한 발화라도 화자의 개성에 따라 서로 다른 스타일의
상체/제스처 동작을 생성하는 모델의 조건 입력으로 사용하는 것이 목표이다.

## Environment & Commands

패키지 매니저는 **pixi** 만 사용한다(pip / conda / venv / uv 사용 금지).
모든 명령은 `PersonalityGesture/` 내부에서 실행된다고 가정한다.

```bash
pixi install                    # 의존성 설치
pixi shell                      # 가상 환경 진입
pixi run python <script>        # 모든 파이썬 스크립트 실행
pixi run test                   # 테스트 (정의되어 있을 때)
pixi run ruff check .           # 린트
pixi run format                 # 포매팅
```

- 어떤 파이썬 스크립트도 `python ...` 로 직접 실행하지 않는다. 항상 `pixi run python ...` 형태로 실행한다.
- 새 의존성은 `pixi add <pkg>` 로 추가하고 `pixi.toml` / `pyproject.toml` 변경분을 커밋한다.

## Code Style

- **PEP 8** 을 엄격히 준수한다. 라인 길이는 88(ruff 기본)로 제한한다.
- Python 3.11 이상을 대상으로 하며, 타입 힌트는 PEP 604 union(`X | Y`) 문법을 사용한다.
- Import 순서: stdlib → third-party → local. 그룹 사이에 한 줄 공백.
- 텐서 shape은 주석으로 명시한다. 예: `# [batch, seq_len, latent_dim]`.
- 논문 수식이나 알고리즘을 구현할 때는 출처(논문/섹션/식 번호)를 주석으로 남긴다.
- 하이퍼파라미터는 `configs/` 아래 YAML에 둔다. 논문 출처가 있는 값은 인용 주석을 함께 둔다.

### Docstring Style — Google Style

모든 공개 함수/클래스/모듈은 **Google 스타일** docstring 을 작성한다.

```python
def encode_audio(waveform: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
    """Wav2Vec2 인코더로 오디오를 임베딩한다.

    Args:
        waveform: 입력 오디오 텐서. shape `[batch, num_samples]`, dtype `float32`.
        sample_rate: 입력 샘플레이트(Hz). 기본값 16000.

    Returns:
        오디오 임베딩 텐서. shape `[batch, time, 768]`.

    Raises:
        ValueError: `waveform` 이 2D 가 아닐 때.
    """
```

- 섹션 헤더는 `Args:`, `Returns:`, `Yields:`, `Raises:`, `Example:`, `Note:` 를 사용한다.
- 첫 줄은 한 문장 요약(명령형). 본문이 필요하면 한 줄 공백 후 이어 쓴다.
- 텐서 인자는 shape 와 dtype 을 함께 적는다.
- 클래스는 클래스 docstring 에 역할 요약과 주요 attribute 를 `Attributes:` 섹션으로 기술한다.

## Repository Layout

모든 Python 모듈은 `src/` 아래에 둔다. `pyproject.toml` 의 `[tool.pixi.activation.env]`
가 `PYTHONPATH=$PIXI_PROJECT_ROOT/src` 를 설정하므로, 어디에서 `pixi run` 하든
`from models...`, `from eval...` 같은 import 가 그대로 동작한다.

| Path | Purpose |
|------|---------|
| `src/models/` | 모델 구현 (`personality_vq.py` 등) |
| `src/datasets/` | Dataset / split / 전처리 적용 |
| `src/preprocess/` | preprocessor fit/save 스크립트 |
| `src/eval/` | 평가/시각화 (`visualize_codebook.py`, `compare_kmeans.py`) |
| `src/scripts/` | 학습 엔트리포인트 (`train_personality_vq.py`) |
| `configs/` | YAML 학습 config |
| `data/` | 원천 데이터 (`participants.csv`) |
| `docs/` | 아키텍처/설계 문서 |
| `artifacts/`, `checkpoints/`, `reports/` | 학습/평가 산출물 |

엔트리포인트는 모듈 형태로 실행한다. 예: `pixi run python -m scripts.train_personality_vq`,
`pixi run python -m eval.visualize_codebook`.

## Implementation Notes

- 목표 modality 는 음성(audio) + personality(예: Big Five 5D) → 상체/제스처 모션이다. 표정(face) 까지 확장될
  가능성을 염두에 두고, 모듈은 modality 별로 분리 가능하게 설계한다.
- VQ-VAE 등 토크나이저 latent dim 과 Diffusion/Transformer hidden dim 사이에는 명시적 projection 레이어를 둔다.
- Diffusion timestep 관련 텐서 연산은 NaN 이 발생하지 않아야 한다. 새 attention/normalization 을 추가하면
  NaN 체크 테스트를 함께 추가한다.
- 상체 위주(예: SMPL-H 의 43 joints) 표현을 기본으로 한다. 하반신은 노이즈가 크므로 별도 근거 없이 포함하지 않는다.
- 학습은 DDP 멀티 GPU 를 가정해 작성한다. 실험 트래킹은 WandB 를 기본으로 한다.

## Commit & PR Conventions

- 커밋 메시지: **Conventional Commits** (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:` 등).
- PR 제목: `[module] Description` 형식. 예: `[models/vq] Add residual VQ codebook`,
  `[datasets] Wire personality conditioning`.
- 한 PR 은 한 가지 관심사로 제한한다.

## Working Agreements

- 새 파일은 꼭 필요할 때만 만든다. 가능하면 기존 모듈을 수정/확장한다.
- 사용자가 명시적으로 요청하지 않은 한 새로운 `*.md` 문서를 만들지 않는다.
- 스크립트 실행 예시를 안내할 때는 항상 `pixi run ...` 접두사를 포함한다.
