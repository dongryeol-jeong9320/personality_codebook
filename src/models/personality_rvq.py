"""Personality RVQ-VAE — Big Five 5D 점수를 N-level Residual VQ 로 양자화.

`models/personality_vq.py` 가 단일 양자화 단계 + 연속 residual MLP 인 것과 달리,
이 모듈은 N 단계의 codebook 을 스택해 매 단계가 직전 단계의 residual 을 다시
양자화하는 **Residual Vector Quantization** 구조다. 입력은 5D Big Five 점수,
구조는 ``rq-vae-transformer/`` 의 ``Residual VQ`` 를 5D 입력용으로 축소한 버전.

핵심 흐름::

    x [B, 5]
      → MLP encoder → z_e [B, code_dim]
      → residual_1 = z_e
        z_q1, idx1 = quantize_layer_1(residual_1)
        residual_2 = residual_1 - z_q1
        z_q2, idx2 = quantize_layer_2(residual_2)
        ... (N levels)
      → quantized_sum = z_q1 + z_q2 + ... + z_qN
      → STE: z = z_e + (quantized_sum - z_e).detach()
      → MLP decoder → recon [B, 5]

실효 코드 수 = ``K^N`` (예: K=8, N=4 → 4096). 단일 VQ 의 K=32 와 비교해 표현력은
크게 늘면서 codebook 파라미터는 ``N · K · code_dim`` (= 4·8·16 = 512 float).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PersonalityRVQConfig:
    """`PersonalityRVQ` 의 하이퍼파라미터.

    Attributes:
        input_dim: 입력 trait 수. Big Five 면 5.
        code_dim: encoder 출력 / 모든 level codebook 의 차원. 기본 16.
        hidden_dim: encoder / decoder MLP hidden 차원. 기본 64.
        num_levels: residual 양자화 단계 수 N. 기본 4.
        num_codes_per_level: 각 level 의 codebook 크기 K. 기본 8 → 실효 K^N = 4096.
        commitment_beta: 각 level commitment loss 계수. 기본 0.25.
        ema_decay: 각 level EMA 갱신 감쇠율. 기본 0.99.
        ema_epsilon: EMA cluster size smoothing 상수.
        use_ema: True 면 EMA, False 면 gradient VQ.
        dead_code_threshold: epoch usage 비율이 이 값 미만이면 dead code.
    """

    input_dim: int = 5
    code_dim: int = 16
    hidden_dim: int = 64
    num_levels: int = 4
    num_codes_per_level: int = 8
    commitment_beta: float = 0.25
    ema_decay: float = 0.99
    ema_epsilon: float = 1e-5
    use_ema: bool = True
    dead_code_threshold: float = 0.01


class _ResidualVQLayer(nn.Module):
    """RVQ 한 단계 — residual 을 받아 가장 가까운 code 로 양자화한다.

    `PersonalityVQ` 의 codebook 부분을 encoder/decoder 없이 떼어낸 단위.

    Attributes:
        config: 상위 ``PersonalityRVQConfig`` 참조.
        codebook: shape ``[K, code_dim]``. EMA 모드면 buffer, gradient 모드면 Parameter.
    """

    def __init__(
        self,
        num_codes: int,
        code_dim: int,
        commitment_beta: float,
        ema_decay: float,
        ema_epsilon: float,
        use_ema: bool,
    ) -> None:
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_beta = commitment_beta
        self.ema_decay = ema_decay
        self.ema_epsilon = ema_epsilon
        self.use_ema = use_ema

        codebook = torch.randn(num_codes, code_dim) * 0.1
        if use_ema:
            self.register_buffer("codebook", codebook)
            self.register_buffer("ema_cluster_size", torch.zeros(num_codes))
            self.register_buffer("ema_weight_sum", codebook.clone())
        else:
            self.codebook = nn.Parameter(codebook)

        self.register_buffer(
            "epoch_usage", torch.zeros(num_codes), persistent=False
        )

    def _quantize(
        self, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """가장 가까운 code id 와 그 code vector 를 돌려준다.

        Args:
            residual: shape ``[B, code_dim]``.

        Returns:
            indices: ``[B]`` LongTensor.
            z_q:    ``[B, code_dim]`` (codebook gather 결과).
        """
        codebook = self.codebook
        z_sq = (residual**2).sum(dim=-1, keepdim=True)
        c_sq = (codebook**2).sum(dim=-1)
        dot = residual @ codebook.t()
        dist = z_sq + c_sq.unsqueeze(0) - 2.0 * dot
        indices = dist.argmin(dim=-1)
        z_q = F.embedding(indices, codebook)
        return indices, z_q

    @torch.no_grad()
    def _ema_update(
        self, residual: torch.Tensor, indices: torch.Tensor
    ) -> None:
        """EMA 통계로 codebook 갱신."""
        K = self.num_codes
        one_hot = F.one_hot(indices, num_classes=K).to(residual.dtype)
        cluster_size = one_hot.sum(dim=0)
        weight_sum = one_hot.t() @ residual

        self.ema_cluster_size.mul_(self.ema_decay).add_(
            cluster_size, alpha=1.0 - self.ema_decay
        )
        self.ema_weight_sum.mul_(self.ema_decay).add_(
            weight_sum, alpha=1.0 - self.ema_decay
        )

        n = self.ema_cluster_size.sum()
        smoothed = (
            (self.ema_cluster_size + self.ema_epsilon)
            / (n + K * self.ema_epsilon)
            * n
        )
        self.codebook.copy_(self.ema_weight_sum / smoothed.unsqueeze(-1))

    @torch.no_grad()
    def _accumulate_usage(self, indices: torch.Tensor) -> torch.Tensor:
        """이번 batch usage 를 반환하고, 학습 중에만 epoch 누적에 더한다."""
        K = self.num_codes
        usage = torch.bincount(indices, minlength=K).to(self.epoch_usage.dtype)
        if self.training:
            self.epoch_usage += usage
        return usage

    def reset_epoch_usage(self) -> None:
        """epoch 경계에서 누적 usage 를 0으로 초기화."""
        self.epoch_usage.zero_()

    def forward(
        self, residual: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """잔차 ``[B, code_dim]`` 한 단계 양자화.

        Returns:
            dict — ``z_q`` (`[B, code_dim]`), ``indices`` (`[B]`),
            ``commit`` (scalar), ``vq_loss`` (scalar), ``usage`` (`[K]`).
        """
        indices, z_q = self._quantize(residual)

        if self.training and self.use_ema:
            self._ema_update(residual.detach(), indices)

        commit = self.commitment_beta * F.mse_loss(residual, z_q.detach())
        if self.use_ema:
            vq_loss = torch.zeros(
                (), device=residual.device, dtype=residual.dtype
            )
        else:
            vq_loss = F.mse_loss(z_q, residual.detach())

        usage = self._accumulate_usage(indices)
        return {
            "z_q": z_q,
            "indices": indices,
            "commit": commit,
            "vq_loss": vq_loss,
            "usage": usage,
        }


class PersonalityRVQ(nn.Module):
    """Big Five 5D 를 N-level Residual VQ 로 양자화하는 모델.

    Encoder/decoder 는 단일 VQ 와 동일한 두 층 MLP. 가운데 ``num_levels`` 개의
    ``_ResidualVQLayer`` 가 직렬로 residual 을 양자화한다. 최종 reconstruction
    target 은 모든 level z_q 의 합.

    Attributes:
        config: ``PersonalityRVQConfig``.
        encoder: 5D → code_dim 인코더.
        decoder: code_dim → 5D 디코더.
        layers: ``nn.ModuleList`` of ``_ResidualVQLayer``.
    """

    def __init__(self, config: PersonalityRVQConfig | None = None) -> None:
        super().__init__()
        self.config = config or PersonalityRVQConfig()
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
        self.layers = nn.ModuleList(
            [
                _ResidualVQLayer(
                    num_codes=cfg.num_codes_per_level,
                    code_dim=cfg.code_dim,
                    commitment_beta=cfg.commitment_beta,
                    ema_decay=cfg.ema_decay,
                    ema_epsilon=cfg.ema_epsilon,
                    use_ema=cfg.use_ema,
                )
                for _ in range(cfg.num_levels)
            ]
        )

    @property
    def num_levels(self) -> int:
        return self.config.num_levels

    @property
    def num_codes_per_level(self) -> int:
        return self.config.num_codes_per_level

    @property
    def code_dim(self) -> int:
        return self.config.code_dim

    def reset_epoch_usage(self) -> None:
        """모든 level 의 누적 usage 를 0으로 초기화."""
        for layer in self.layers:
            layer.reset_epoch_usage()

    @torch.no_grad()
    def dead_code_masks(self) -> list[torch.Tensor]:
        """level 별 dead-code mask 리스트 (``[K]`` bool × num_levels)."""
        masks = []
        for layer in self.layers:
            total = layer.epoch_usage.sum().clamp(min=1.0)
            ratio = layer.epoch_usage / total
            masks.append(ratio < self.config.dead_code_threshold)
        return masks

    @torch.no_grad()
    def reset_dead_codes(
        self,
        candidate_latents_per_level: list[torch.Tensor],
        candidate_errors: torch.Tensor | None = None,
    ) -> list[int]:
        """level 별 dead code 를 후보 residual latent 로 재초기화한다.

        Args:
            candidate_latents_per_level: 각 level 에 공급할 후보. 길이 ``num_levels``,
                각 ``[N_l, code_dim]``.
            candidate_errors: 후보 추출 시 high-error 우선 정렬 기준. None 이면
                무작위.

        Returns:
            level 별 reset 된 dead code 수 리스트.
        """
        if len(candidate_latents_per_level) != self.num_levels:
            raise ValueError(
                "candidate_latents_per_level 길이가 num_levels 와 달라야 한다"
            )
        n_reset_list: list[int] = []
        for layer, cands in zip(self.layers, candidate_latents_per_level):
            if cands.numel() == 0:
                n_reset_list.append(0)
                continue
            total = layer.epoch_usage.sum().clamp(min=1.0)
            ratio = layer.epoch_usage / total
            dead = ratio < self.config.dead_code_threshold
            n_dead = int(dead.sum().item())
            if n_dead == 0:
                n_reset_list.append(0)
                continue

            N = cands.shape[0]
            if (
                candidate_errors is not None
                and candidate_errors.numel() == N
            ):
                order = torch.argsort(candidate_errors, descending=True)
            else:
                order = torch.randperm(N, device=cands.device)
            picks = order[:n_dead]
            if picks.numel() < n_dead:
                reps = (n_dead + picks.numel() - 1) // picks.numel()
                picks = picks.repeat(reps)[:n_dead]
            new_codes = cands[picks].detach()
            dead_idx = torch.nonzero(dead, as_tuple=False).squeeze(-1)
            layer.codebook[dead_idx] = new_codes
            if layer.use_ema:
                layer.ema_weight_sum[dead_idx] = new_codes
                layer.ema_cluster_size[dead_idx] = 1.0
            n_reset_list.append(n_dead)
        return n_reset_list

    def diversity_loss(self) -> torch.Tensor:
        """모든 level codebook 의 평균 pairwise-distance 역수 페널티."""
        terms = []
        for layer in self.layers:
            K = layer.num_codes
            c = layer.codebook
            d = torch.cdist(c.unsqueeze(0), c.unsqueeze(0)).squeeze(0)
            mask = ~torch.eye(K, dtype=torch.bool, device=c.device)
            terms.append((1.0 / (d[mask] + 1.0)).mean())
        return torch.stack(terms).mean()

    def usage_balance_loss(
        self, usages: list[torch.Tensor]
    ) -> torch.Tensor:
        """level 별 batch usage 가 uniform 에서 벗어나는 정도(KL) 평균."""
        terms = []
        for usage in usages:
            K = usage.shape[0]
            p = (usage + 1e-6) / (usage.sum() + 1e-6 * K)
            uniform = torch.full_like(p, 1.0 / K)
            terms.append(F.kl_div(p.log(), uniform, reduction="sum"))
        return torch.stack(terms).mean()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """`[B, input_dim]` 입력을 ``num_levels`` 단계 양자화.

        Returns:
            dict — 키 목록:
                - ``z``        : ``[B, code_dim]`` straight-through 합.
                - ``z_e``      : ``[B, code_dim]`` encoder 출력.
                - ``z_q_sum``  : ``[B, code_dim]`` 양자화된 합 (detach 아님).
                - ``indices``  : ``[B, num_levels]`` level 별 code id.
                - ``commitment_loss``: 모든 level commit 합 스칼라.
                - ``vq_loss``  : 모든 level vq loss 합 (EMA 면 0).
                - ``recon``    : ``[B, input_dim]`` decoder 출력.
                - ``usage_per_level``: list of ``[K_l]`` batch usage.
                - ``residuals_per_level``: list of ``[B, code_dim]`` — 각 level 입력
                  residual (dead-code reset 후보로 사용).
        """
        z_e = self.encoder(x)
        residual = z_e
        residuals: list[torch.Tensor] = []
        quantized_list: list[torch.Tensor] = []
        indices_list: list[torch.Tensor] = []
        commit_terms: list[torch.Tensor] = []
        vq_terms: list[torch.Tensor] = []
        usage_list: list[torch.Tensor] = []

        for layer in self.layers:
            residuals.append(residual)
            out = layer(residual)
            quantized_list.append(out["z_q"])
            indices_list.append(out["indices"])
            commit_terms.append(out["commit"])
            vq_terms.append(out["vq_loss"])
            usage_list.append(out["usage"])
            # 다음 level 입력은 (current residual - z_q.detach()).
            # detach 로 누적 STE noise 가 다음 level 에 새지 않게 한다.
            residual = residual - out["z_q"].detach()

        quantized_sum = torch.stack(quantized_list, dim=0).sum(dim=0)
        # 전체 합에 대한 straight-through: forward = quantized_sum, backward = z_e.
        z_st = z_e + (quantized_sum - z_e).detach()
        recon = self.decoder(z_st)

        commitment_loss = torch.stack(commit_terms).sum()
        vq_loss = torch.stack(vq_terms).sum()
        indices_tensor = torch.stack(indices_list, dim=-1)  # [B, num_levels]

        return {
            "z": z_st,
            "z_e": z_e,
            "z_q_sum": quantized_sum,
            "indices": indices_tensor,
            "commitment_loss": commitment_loss,
            "vq_loss": vq_loss,
            "recon": recon,
            "usage_per_level": usage_list,
            "residuals_per_level": residuals,
        }


@dataclass
class PersonalityRVQEncoderOutput:
    """`PersonalityRVQEncoder` 의 반환값.

    Attributes:
        z_personality: ``[B, code_dim]`` straight-through quantized 합.
        info: forward dict (indices, recon, usage_per_level, commitment_loss, ...).
    """

    z_personality: torch.Tensor
    info: dict[str, torch.Tensor] = field(default_factory=dict)


class PersonalityRVQEncoder(nn.Module):
    """Generator 가 직접 호출할 wrapper. ``PersonalityRVQ`` 만 감싼다.

    단일 VQ 버전 (`PersonalityEncoder`) 과 달리 별도 continuous residual MLP 는
    포함하지 않는다 — RVQ 자체가 residual 을 다단계로 양자화하기 때문.

    Attributes:
        rvq: ``PersonalityRVQ`` 인스턴스.
    """

    def __init__(
        self, config: PersonalityRVQConfig | None = None
    ) -> None:
        super().__init__()
        self.rvq = PersonalityRVQ(config)

    def forward(self, x: torch.Tensor) -> PersonalityRVQEncoderOutput:
        """``[B, 5]`` 표준화 Big Five 에서 personality 조건 벡터를 만든다.

        Returns:
            `PersonalityRVQEncoderOutput`. ``info`` 키는 `PersonalityRVQ.forward`
            의 dict 와 동일.
        """
        out = self.rvq(x)
        return PersonalityRVQEncoderOutput(z_personality=out["z"], info=out)

    @torch.no_grad()
    def encode_indices(self, x: torch.Tensor) -> torch.Tensor:
        """추론 시 ``[B, num_levels]`` 레벨별 code id 만 빠르게 얻는다."""
        was_training = self.rvq.training
        self.rvq.eval()
        try:
            out = self.rvq(x)
        finally:
            if was_training:
                self.rvq.train()
        return out["indices"]

    @torch.no_grad()
    def decode_codes(self, indices: torch.Tensor) -> torch.Tensor:
        """``[B, num_levels]`` level 별 code id 로부터 ``z_personality`` 를 복원한다.

        Args:
            indices: shape ``[B, num_levels]`` LongTensor.

        Returns:
            ``[B, code_dim]`` — level 별 code vector 의 합.
        """
        if indices.dim() != 2 or indices.shape[1] != self.rvq.num_levels:
            raise ValueError(
                f"indices shape 은 [B, num_levels={self.rvq.num_levels}] 여야 한다"
            )
        out = torch.zeros(
            indices.shape[0],
            self.rvq.code_dim,
            device=indices.device,
            dtype=self.rvq.layers[0].codebook.dtype,
        )
        for i, layer in enumerate(self.rvq.layers):
            out = out + F.embedding(indices[:, i], layer.codebook)
        return out


__all__ = [
    "PersonalityRVQ",
    "PersonalityRVQConfig",
    "PersonalityRVQEncoder",
    "PersonalityRVQEncoderOutput",
]
