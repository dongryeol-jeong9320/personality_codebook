"""Personality VQ — Big Five 5D 점수를 이산 personality code로 양자화한다.

`docs/personality_vq.md` §4 의 Discrete-Continuous Hybrid Personality Encoder 를
구현한다. 모듈은 다음 세 가지로 구성된다.

- `PersonalityVQ`        : MLP encoder + EMA VQ codebook + decoder head
- `PersonalityContinuous`: norm 제한된 within-code residual
- `PersonalityEncoder`   : 위 둘을 합쳐 `z_personality` 와 info dict 를 반환

입력은 §3.1 에서 정의한 표준화된 Big Five `[B, 5]` 이다. preprocessor 자체는 이
모듈 바깥에서 fit/apply 한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PersonalityVQConfig:
    """`PersonalityVQ` 의 하이퍼파라미터.

    Attributes:
        input_dim: 입력 trait 수. Big Five 면 5.
        code_dim: codebook entry 의 차원. 기본 16.
        hidden_dim: encoder / decoder MLP hidden 차원. 기본 64.
        num_codes: codebook 크기 `K`. 기본 32.
        commitment_beta: commitment loss 계수. 기본 0.25.
        ema_decay: codebook EMA 갱신 감쇠율. 기본 0.99.
        ema_epsilon: EMA cluster size Laplace smoothing 상수.
        use_ema: True 면 EMA 업데이트, False 면 gradient VQ.
        dead_code_threshold: epoch usage 비율이 이 값 미만이면 dead code 로 본다.
    """

    input_dim: int = 5
    code_dim: int = 16
    hidden_dim: int = 64
    num_codes: int = 32
    commitment_beta: float = 0.25
    ema_decay: float = 0.99
    ema_epsilon: float = 1e-5
    use_ema: bool = True
    dead_code_threshold: float = 0.01


@dataclass
class PersonalityContinuousConfig:
    """`PersonalityContinuous` 의 하이퍼파라미터.

    Attributes:
        input_dim: 입력 trait 수.
        hidden_dim: residual MLP hidden 차원.
        residual_dim: residual 출력 차원. `PersonalityVQ.code_dim` 과 일치해야 한다.
        max_norm: residual 의 L2-norm 상한. 0 이면 제한하지 않는다.
        alpha_residual: 최종 합성에서 residual 의 가중치.
    """

    input_dim: int = 5
    hidden_dim: int = 64
    residual_dim: int = 16
    max_norm: float = 0.3
    alpha_residual: float = 0.3


class PersonalityVQ(nn.Module):
    """Big Five 5D 를 discrete personality code 로 양자화하는 VQ 모듈.

    Encoder 와 decoder 는 각각 두 층 MLP 다. Codebook 은 EMA 업데이트(기본) 또는
    gradient VQ 로 갱신한다. Straight-through estimator 로 encoder 에 gradient 가
    그대로 흐른다.

    Attributes:
        config: 모듈 하이퍼파라미터.
        encoder: `[B, input_dim] -> [B, code_dim]` MLP.
        decoder: `[B, code_dim] -> [B, input_dim]` MLP (recon head).
        codebook: `[num_codes, code_dim]` buffer(EMA) 또는 Parameter(non-EMA).
    """

    def __init__(self, config: PersonalityVQConfig | None = None) -> None:
        super().__init__()
        self.config = config or PersonalityVQConfig()
        cfg = self.config

        self.encoder = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.code_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(cfg.code_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.input_dim),
        )

        codebook = torch.randn(cfg.num_codes, cfg.code_dim) * 0.1
        if cfg.use_ema:
            # EMA 모드: codebook 은 buffer 로 두고 EMA 통계로 직접 갱신한다.
            self.register_buffer("codebook", codebook)
            self.register_buffer(
                "ema_cluster_size", torch.zeros(cfg.num_codes)
            )
            self.register_buffer("ema_weight_sum", codebook.clone())
        else:
            self.codebook = nn.Parameter(codebook)

        # epoch 단위 누적 usage. 학습 루프가 epoch 마다 reset 한다.
        self.register_buffer(
            "epoch_usage", torch.zeros(cfg.num_codes), persistent=False
        )

    @property
    def num_codes(self) -> int:
        return self.config.num_codes

    @property
    def code_dim(self) -> int:
        return self.config.code_dim

    def _quantize(self, z_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`z_e [B, D]` 를 가장 가까운 codebook entry 로 양자화한다.

        Args:
            z_e: encoder 출력. shape `[B, code_dim]`.

        Returns:
            indices: `[B]` 가장 가까운 code id.
            z_q:    `[B, code_dim]` 선택된 code vector (detached).
        """
        # 거리 = ||z_e||^2 + ||c||^2 - 2 * z_e @ c^T
        codebook = self.codebook
        z_sq = (z_e**2).sum(dim=-1, keepdim=True)  # [B, 1]
        c_sq = (codebook**2).sum(dim=-1)  # [K]
        dot = z_e @ codebook.t()  # [B, K]
        dist = z_sq + c_sq.unsqueeze(0) - 2.0 * dot  # [B, K]

        indices = dist.argmin(dim=-1)  # [B]
        z_q = F.embedding(indices, codebook)  # [B, code_dim]
        return indices, z_q

    @torch.no_grad()
    def _ema_update(self, z_e: torch.Tensor, indices: torch.Tensor) -> None:
        """EMA 로 codebook 통계를 갱신한다.

        Args:
            z_e: encoder 출력. shape `[B, code_dim]`.
            indices: 양자화된 code id. shape `[B]`.
        """
        cfg = self.config
        K = cfg.num_codes

        one_hot = F.one_hot(indices, num_classes=K).to(z_e.dtype)  # [B, K]
        cluster_size = one_hot.sum(dim=0)  # [K]
        weight_sum = one_hot.t() @ z_e  # [K, code_dim]

        self.ema_cluster_size.mul_(cfg.ema_decay).add_(
            cluster_size, alpha=1.0 - cfg.ema_decay
        )
        self.ema_weight_sum.mul_(cfg.ema_decay).add_(
            weight_sum, alpha=1.0 - cfg.ema_decay
        )

        # Laplace smoothing 으로 0-divide 회피.
        n = self.ema_cluster_size.sum()
        smoothed = (
            (self.ema_cluster_size + cfg.ema_epsilon)
            / (n + K * cfg.ema_epsilon)
            * n
        )
        self.codebook.copy_(self.ema_weight_sum / smoothed.unsqueeze(-1))

    @torch.no_grad()
    def _accumulate_usage(self, indices: torch.Tensor) -> torch.Tensor:
        """이번 batch 의 code usage 카운트를 반환하고, 학습 중에만 epoch 누적에 더한다.

        Args:
            indices: shape `[B]`.

        Returns:
            batch usage. shape `[K]`, dtype float.
        """
        K = self.config.num_codes
        usage = torch.bincount(indices, minlength=K).to(self.epoch_usage.dtype)
        if self.training:
            self.epoch_usage += usage
        return usage

    def reset_epoch_usage(self) -> None:
        """epoch 경계에서 누적 usage 를 0 으로 초기화한다."""
        self.epoch_usage.zero_()

    @torch.no_grad()
    def dead_code_mask(self) -> torch.Tensor:
        """현재 누적 usage 기준 dead code 마스크를 돌려준다.

        Returns:
            `[K]` bool tensor. True 면 dead code.
        """
        total = self.epoch_usage.sum().clamp(min=1.0)
        ratio = self.epoch_usage / total
        return ratio < self.config.dead_code_threshold

    @torch.no_grad()
    def reset_dead_codes(
        self,
        candidate_latents: torch.Tensor,
        candidate_errors: torch.Tensor | None = None,
    ) -> int:
        """Dead code 를 최근 batch 의 high-error sample latent 로 재초기화한다.

        Args:
            candidate_latents: 후보 encoder 출력. shape `[N, code_dim]`.
            candidate_errors: 각 후보의 recon 오차. shape `[N]`. `None` 이면 무작위
                선택한다.

        Returns:
            실제로 reset 된 dead code 수.
        """
        if candidate_latents.numel() == 0:
            return 0

        dead = self.dead_code_mask()
        n_dead = int(dead.sum().item())
        if n_dead == 0:
            return 0

        N = candidate_latents.shape[0]
        if candidate_errors is not None and candidate_errors.numel() == N:
            order = torch.argsort(candidate_errors, descending=True)
        else:
            order = torch.randperm(N, device=candidate_latents.device)

        picks = order[:n_dead]
        # 후보가 dead code 수보다 적으면 wrap around.
        if picks.numel() < n_dead:
            reps = (n_dead + picks.numel() - 1) // picks.numel()
            picks = picks.repeat(reps)[:n_dead]

        new_codes = candidate_latents[picks].detach()
        dead_idx = torch.nonzero(dead, as_tuple=False).squeeze(-1)
        self.codebook[dead_idx] = new_codes

        if self.config.use_ema:
            # EMA 통계도 새 code 에 맞춰 재설정해 다음 batch 부터 정상 추적되게 한다.
            self.ema_weight_sum[dead_idx] = new_codes
            self.ema_cluster_size[dead_idx] = 1.0

        return n_dead

    def diversity_loss(self) -> torch.Tensor:
        """Codebook entry 들이 너무 가까이 붙는 것을 막는 보조 손실.

        Returns:
            스칼라 텐서. 모든 code 쌍의 pairwise distance 의 역수 평균.
        """
        K = self.config.num_codes
        c = self.codebook
        # [K, K] pairwise squared distance.
        d = torch.cdist(c.unsqueeze(0), c.unsqueeze(0)).squeeze(0)
        mask = ~torch.eye(K, dtype=torch.bool, device=c.device)
        # 가까울수록 큰 페널티. 1 / (d + 1) 로 안정화.
        return (1.0 / (d[mask] + 1.0)).mean()

    def usage_balance_loss(self, usage: torch.Tensor) -> torch.Tensor:
        """Batch usage 분포가 uniform 에서 벗어나는 정도(KL).

        Args:
            usage: batch code usage. shape `[K]`.

        Returns:
            스칼라 KL(uniform || p_usage).
        """
        K = usage.shape[0]
        p = (usage + 1e-6) / (usage.sum() + 1e-6 * K)
        uniform = torch.full_like(p, 1.0 / K)
        return F.kl_div(p.log(), uniform, reduction="sum")

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """`[B, input_dim]` 표준화 Big Five 를 양자화한다.

        Args:
            x: 표준화된 Big Five. shape `[B, input_dim]`.

        Returns:
            `docs/personality_vq.md` §4.1 의 출력 계약을 따르는 dict.
        """
        z_e = self.encoder(x)  # [B, code_dim]
        indices, z_q = self._quantize(z_e)  # [B], [B, code_dim]

        if self.training and self.config.use_ema:
            self._ema_update(z_e.detach(), indices)

        # Straight-through: forward 는 z_q, backward 는 z_e.
        z_st = z_e + (z_q - z_e).detach()

        commitment_loss = self.config.commitment_beta * F.mse_loss(
            z_e, z_q.detach()
        )

        if self.config.use_ema:
            vq_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        else:
            # non-EMA: codebook 도 gradient 로 학습한다.
            vq_loss = F.mse_loss(z_q, z_e.detach())

        usage = self._accumulate_usage(indices)
        recon = self.decoder(z_st)  # [B, input_dim]

        return {
            "z": z_st,
            "z_e": z_e,
            "z_q": z_q,
            "indices": indices,
            "commitment_loss": commitment_loss,
            "vq_loss": vq_loss,
            "recon": recon,
            "usage": usage,
        }


class PersonalityContinuous(nn.Module):
    """같은 discrete code 안에서의 미세 개인차를 표현하는 residual 인코더.

    출력은 L2-norm 이 `config.max_norm` 이하로 잘려, discrete code 의 의미를
    덮어쓰지 않도록 제한된다.

    Attributes:
        config: 모듈 하이퍼파라미터.
        net: residual MLP.
    """

    def __init__(
        self, config: PersonalityContinuousConfig | None = None
    ) -> None:
        super().__init__()
        self.config = config or PersonalityContinuousConfig()
        cfg = self.config

        self.net = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.residual_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """표준화 Big Five 에서 norm 제한된 residual 을 산출한다.

        Args:
            x: 표준화된 Big Five. shape `[B, input_dim]`.

        Returns:
            residual. shape `[B, residual_dim]`, `||r|| <= max_norm`.
        """
        r = self.net(x)  # [B, residual_dim]
        if self.config.max_norm and self.config.max_norm > 0:
            norm = r.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = (self.config.max_norm / norm).clamp(max=1.0)
            r = r * scale
        return r


@dataclass
class PersonalityEncoderOutput:
    """`PersonalityEncoder` 의 반환값.

    Attributes:
        z_personality: 최종 조건 벡터. shape `[B, code_dim]`.
        info: discrete / continuous 경로의 부수 정보 dict. 키 목록은
            `PersonalityEncoder.forward` 의 docstring 참조.
    """

    z_personality: torch.Tensor
    info: dict[str, torch.Tensor] = field(default_factory=dict)


class PersonalityEncoder(nn.Module):
    """`PersonalityVQ` + `PersonalityContinuous` 를 묶는 wrapper.

    Generator 가 이 모듈을 직접 호출해 `z_personality` 와 학습/추론 로그용 `info`
    dict 를 받는다.

    Attributes:
        vq: discrete 경로.
        residual: continuous 경로.
        alpha_residual: 최종 합성에서 residual 가중치.
    """

    def __init__(
        self,
        vq_config: PersonalityVQConfig | None = None,
        residual_config: PersonalityContinuousConfig | None = None,
    ) -> None:
        super().__init__()
        self.vq = PersonalityVQ(vq_config)
        self.residual = PersonalityContinuous(residual_config)
        if self.residual.config.residual_dim != self.vq.code_dim:
            raise ValueError(
                "residual_dim must equal vq code_dim for additive composition: "
                f"{self.residual.config.residual_dim} != {self.vq.code_dim}"
            )
        self.alpha_residual = self.residual.config.alpha_residual

    def forward(self, x: torch.Tensor) -> PersonalityEncoderOutput:
        """`[B, 5]` 표준화 Big Five 에서 personality 조건 벡터를 만든다.

        Args:
            x: 표준화된 Big Five. shape `[B, input_dim]`.

        Returns:
            `PersonalityEncoderOutput` — `z_personality` 와 `info` 를 담는다.
            `info` 키:
                - `indices`        : `[B]` LongTensor, 선택된 code id.
                - `z_discrete`     : `[B, code_dim]`, straight-through quantized.
                - `z_continuous`   : `[B, code_dim]`, norm 제한된 residual.
                - `recon`          : `[B, input_dim]`, recon head 출력.
                - `usage`          : `[K]`, batch usage count.
                - `commitment_loss`: 스칼라.
                - `vq_loss`        : 스칼라.
        """
        vq_out = self.vq(x)
        residual = self.residual(x)  # [B, code_dim]

        z_personality = vq_out["z"] + self.alpha_residual * residual

        info: dict[str, torch.Tensor] = {
            "indices": vq_out["indices"],
            "z_discrete": vq_out["z"],
            "z_continuous": residual,
            "recon": vq_out["recon"],
            "usage": vq_out["usage"],
            "commitment_loss": vq_out["commitment_loss"],
            "vq_loss": vq_out["vq_loss"],
        }
        return PersonalityEncoderOutput(z_personality=z_personality, info=info)

    @torch.no_grad()
    def encode_indices(self, x: torch.Tensor) -> torch.Tensor:
        """추론 시 code id 만 빠르게 얻는다.

        Args:
            x: 표준화된 Big Five. shape `[B, input_dim]`.

        Returns:
            `[B]` LongTensor.
        """
        was_training = self.vq.training
        self.vq.eval()
        try:
            z_e = self.vq.encoder(x)
            indices, _ = self.vq._quantize(z_e)
        finally:
            if was_training:
                self.vq.train()
        return indices

    @torch.no_grad()
    def decode_codes(self, indices: torch.Tensor) -> torch.Tensor:
        """code id 만으로 `z_personality` (residual=0) 를 구성한다.

        Args:
            indices: `[B]` LongTensor.

        Returns:
            `[B, code_dim]` code vector. forced code 추론에 사용한다.
        """
        return F.embedding(indices, self.vq.codebook)


__all__ = [
    "PersonalityVQ",
    "PersonalityVQConfig",
    "PersonalityContinuous",
    "PersonalityContinuousConfig",
    "PersonalityEncoder",
    "PersonalityEncoderOutput",
]
