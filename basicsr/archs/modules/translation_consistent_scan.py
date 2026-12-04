"""Translation-consistent local-structure state-space scan (TC-LSS)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.archs.mambairv2light_arch import (
    ASSM, Selective_Scan, index_reverse, semantic_neighbor)


def _snake_rows(size):
    return [r * size + (c if r % 2 == 0 else size - 1 - c)
            for r in range(size) for c in range(size)]


def _snake_cols(size):
    return [(r if c % 2 == 0 else size - 1 - r) * size + c
            for c in range(size) for r in range(size)]


def _diagonal(size):
    order = []
    for diagonal in range(2 * size - 1):
        points = [(row, diagonal - row) for row in range(size)
                  if 0 <= diagonal - row < size]
        if diagonal % 2:
            points.reverse()
        order.extend(row * size + col for row, col in points)
    return order


def _morton(size):
    bits = max(1, math.ceil(math.log2(size)))

    def code(index):
        row, col = divmod(index, size)
        value = 0
        for bit in range(bits):
            value |= ((col >> bit) & 1) << (2 * bit)
            value |= ((row >> bit) & 1) << (2 * bit + 1)
        return value

    return sorted(range(size * size), key=code)


def _permutations(size):
    diagonal = _diagonal(size)
    anti = [row * size + (size - 1 - col)
            for index in diagonal for row, col in [divmod(index, size)]]
    return torch.tensor([
        _snake_rows(size), _snake_cols(size), diagonal, anti, _morton(size)
    ], dtype=torch.long)


class TranslationConsistentASSM(ASSM):
    """Structure-routed ASSM with shifted consistency and two scan kernels.

    Direction descriptors are computed per channel before aggregation.  This is
    essential because the input has already passed LayerNorm and its direct
    channel mean is approximately zero.  Hard routes define the permutation;
    soft routes provide stable JS-consistency and mutual-information routing
    gradients.  A single, unshifted hard route defines the scan permutation;
    the shifted view is used only as an aligned consistency target.  This
    avoids averaging two ranks, which does not in general produce a valid
    local scan permutation.
    """

    def __init__(self, dim, d_state, input_resolution, num_tokens=64,
                 inner_rank=32, mlp_ratio=1., block_size=16,
                 prompt_scale=0.1, bidirectional=True,
                 topology_temperature=1.0):
        super().__init__(dim, d_state, input_resolution, num_tokens,
                         inner_rank, mlp_ratio)
        self.block_size = int(block_size)
        self.shift_size = self.block_size // 2
        self.num_topologies = 5
        self.bidirectional = bool(bidirectional)
        self.topology_temperature = float(topology_temperature)
        hidden = max(dim // 4, 8)
        self.topology_router = nn.Sequential(
            nn.Linear(6, hidden), nn.GELU(),
            nn.Linear(hidden, self.num_topologies))
        self.topology_embedding = nn.Parameter(
            torch.empty(self.num_topologies, d_state))
        nn.init.trunc_normal_(self.topology_embedding, std=0.02)
        self.topology_prompt_scale = nn.Parameter(
            torch.tensor(float(prompt_scale)))
        self.register_buffer('local_permutations',
                             _permutations(self.block_size), persistent=False)

        if self.bidirectional:
            scan_dim = int(dim * mlp_ratio)
            self.reverse_selective_scan = Selective_Scan(
                d_model=scan_dim, d_state=d_state, expand=1)
            self.direction_fusion_logit = nn.Parameter(torch.zeros(scan_dim))

        self.last_consistency_loss = None
        self.last_balance_loss = None
        self.last_conditional_entropy_loss = None
        self.last_mutual_information_loss = None
        self.last_confidence_loss = None
        self.last_route_marginal = None
        self.last_route_pmax = None
        self.last_route_entropy = None
        self.last_hard_route_histogram = None
        self.last_shift_hard_agreement = None
        self.last_descriptor_energy = None

    def _semantic_route(self, logits):
        if self.training:
            return F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
        ids = logits.argmax(dim=-1)
        return F.one_hot(ids, num_classes=logits.shape[-1]).to(logits.dtype)

    def _topology_route(self, logits):
        temperature = max(self.topology_temperature, 1e-4)
        soft = F.softmax(logits / temperature, dim=-1)
        ids = soft.argmax(dim=-1)
        hard = F.one_hot(ids, num_classes=logits.shape[-1]).to(logits.dtype)
        if self.training:
            # Deterministic straight-through routing removes the train/eval
            # mismatch caused by sampling almost-uniform Gumbel routes while
            # retaining gradients from the main reconstruction objective.
            hard = hard + soft - soft.detach()
        return hard, soft

    def set_topology_temperature(self, temperature):
        """Update routing temperature without adding checkpoint state."""
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                f'topology temperature must be finite and positive, got '
                f'{temperature}.')
        self.topology_temperature = temperature

    def _descriptors(self, feature):
        """Return normalized directional energies and signed anisotropies."""
        block = self.block_size
        gx = F.pad(feature[:, :, :, 1:] - feature[:, :, :, :-1],
                   (0, 1, 0, 0))
        gy = F.pad(feature[:, :, 1:, :] - feature[:, :, :-1, :],
                   (0, 0, 0, 1))
        gd1 = F.pad(feature[:, :, 1:, 1:] - feature[:, :, :-1, :-1],
                    (0, 1, 0, 1))
        gd2 = F.pad(feature[:, :, 1:, :-1] - feature[:, :, :-1, 1:],
                    (1, 0, 0, 1))

        def pool(value):
            energy = value.abs().mean(dim=1, keepdim=True)
            return F.avg_pool2d(energy, block, block).flatten(1)

        ex, ey, ed1, ed2 = pool(gx), pool(gy), pool(gd1), pool(gd2)
        energy = torch.stack([ex, ey, ed1, ed2], dim=-1)
        scale = energy.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        normalized = torch.log1p(energy / scale)
        anisotropy_xy = (ex - ey) / (ex + ey + 1e-6)
        anisotropy_diag = (ed1 - ed2) / (ed1 + ed2 + 1e-6)
        descriptors = torch.cat([
            normalized,
            anisotropy_xy.unsqueeze(-1),
            anisotropy_diag.unsqueeze(-1)], dim=-1)
        self.last_descriptor_energy = energy.mean().detach()
        return descriptors

    def _rank(self, route_ids, height, width):
        block = self.block_size
        batch = route_ids.shape[0]
        blocks_h, blocks_w = height // block, width // block
        order = self.local_permutations[route_ids]
        local_row = torch.div(order, block, rounding_mode='floor')
        local_col = order.remainder(block)
        rows = torch.arange(blocks_h, device=route_ids.device)
        cols = torch.arange(blocks_w, device=route_ids.device)
        grid_row, grid_col = torch.meshgrid(rows, cols, indexing='ij')
        offsets = (grid_row.flatten() * block * width +
                   grid_col.flatten() * block).view(1, -1, 1)
        global_order = (offsets + local_row * width + local_col).reshape(
            batch, height * width)
        rank = torch.empty_like(global_order)
        positions = torch.arange(height * width, device=route_ids.device)
        rank.scatter_(1, global_order, positions.view(1, -1).expand(batch, -1))
        return rank

    def _partition(self, feature, shift):
        batch, _, height, width = feature.shape
        shifted = torch.roll(feature, shifts=(-shift, -shift), dims=(2, 3))
        logits = self.topology_router(self._descriptors(shifted))
        hard_policy, soft_policy = self._topology_route(logits)
        route_ids = hard_policy.detach().argmax(dim=-1)
        rank = self._rank(route_ids, height, width).view(batch, height, width)
        blocks_h, blocks_w = height // self.block_size, width // self.block_size

        def expand(policy):
            dense = policy.view(
                batch, blocks_h, blocks_w, self.num_topologies)
            dense = dense.repeat_interleave(self.block_size, 1)
            return dense.repeat_interleave(self.block_size, 2)

        dense_hard = expand(hard_policy)
        dense_soft = expand(soft_policy)
        if shift:
            rank = torch.roll(rank, shifts=(shift, shift), dims=(1, 2))
            dense_hard = torch.roll(
                dense_hard, shifts=(shift, shift), dims=(1, 2))
            dense_soft = torch.roll(
                dense_soft, shifts=(shift, shift), dims=(1, 2))
        return rank.flatten(1), dense_hard, dense_soft

    @staticmethod
    def _js_divergence(probability_a, probability_b):
        eps = 1e-7
        probability_a = probability_a.clamp_min(eps)
        probability_b = probability_b.clamp_min(eps)
        mixture = 0.5 * (probability_a + probability_b)
        kl_a = (probability_a * (probability_a.log() - mixture.log())).sum(-1)
        kl_b = (probability_b * (probability_b.log() - mixture.log())).sum(-1)
        # Numerical round-off can make an exact-zero JS divergence very
        # slightly negative in float32; the mathematical quantity is >= 0.
        return (0.5 * (kl_a + kl_b).mean()).clamp_min(0.0)

    def _route_objectives(self, probability_a, probability_b):
        """Return consistency and confident-but-balanced routing objectives.

        Minimizing only shifted JS divergence and marginal KL has the trivial
        solution ``p(route | block) = Uniform``.  Adding conditional entropy
        yields, up to the constant ``log(K)``, the negative mutual information
        objective ``H(route | block) - H(route)``: assignments are encouraged
        to be confident while the batch marginal remains balanced.
        """
        eps = 1e-7
        probability_a = probability_a.clamp_min(eps)
        probability_b = probability_b.clamp_min(eps)
        consistency = self._js_divergence(probability_a, probability_b)
        conditional_entropy = -0.5 * (
            (probability_a * probability_a.log()).sum(-1).mean() +
            (probability_b * probability_b.log()).sum(-1).mean())
        marginal = 0.5 * (probability_a + probability_b).mean(
            dim=(0, 1, 2))
        marginal = marginal.clamp_min(eps)
        marginal_balance = (
            marginal * (marginal.log() + math.log(self.num_topologies))).sum()
        mutual_information = conditional_entropy + marginal_balance
        confidence = 1.0 - 0.5 * (
            probability_a.max(dim=-1).values.mean() +
            probability_b.max(dim=-1).values.mean())
        return (consistency, marginal_balance, conditional_entropy,
                mutual_information, confidence, marginal)

    def _record_route_diagnostics(self, soft_0, soft_1, hard_0, hard_1):
        """Store detached diagnostics used to detect uniform route collapse."""
        entropy = -0.5 * (
            (soft_0.clamp_min(1e-7) * soft_0.clamp_min(1e-7).log())
            .sum(-1).mean() +
            (soft_1.clamp_min(1e-7) * soft_1.clamp_min(1e-7).log())
            .sum(-1).mean())
        pmax = 0.5 * (
            soft_0.max(dim=-1).values.mean() +
            soft_1.max(dim=-1).values.mean())
        histogram = 0.5 * (hard_0 + hard_1).mean(dim=(0, 1, 2))
        agreement = (hard_0.argmax(dim=-1) == hard_1.argmax(dim=-1)).float().mean()
        self.last_route_pmax = pmax.detach()
        self.last_route_entropy = entropy.detach()
        self.last_hard_route_histogram = histogram.detach()
        self.last_shift_hard_agreement = agreement.detach()

    def forward(self, x, x_size, token):
        batch, length, channels = x.shape
        height, width = x_size
        if height % self.block_size or width % self.block_size:
            raise ValueError(
                f'Feature size {(height, width)} must be divisible by '
                f'TC-LSS block size {self.block_size}.')

        full_embedding = self.embeddingB.weight @ token.weight
        semantic_policy = self._semantic_route(self.route(x))
        semantic_ids = semantic_policy.detach().argmax(dim=-1)
        semantic_prompt = semantic_policy @ full_embedding

        feature = x.transpose(1, 2).reshape(
            batch, channels, height, width).contiguous()
        rank_0, hard_0, soft_0 = self._partition(feature, 0)
        _, hard_1, soft_1 = self._partition(feature, self.shift_size)
        # rank_0 is a true permutation assembled from one legal scan topology
        # per unshifted block.  The shifted view supervises the router only.
        topology_rank = rank_0.to(x.dtype)
        dense_hard = hard_0

        (self.last_consistency_loss, self.last_balance_loss,
         self.last_conditional_entropy_loss,
         self.last_mutual_information_loss, self.last_confidence_loss,
         marginal) = self._route_objectives(soft_0, soft_1)
        self.last_route_marginal = marginal.detach()
        self._record_route_diagnostics(soft_0, soft_1, hard_0, hard_1)

        topology_prompt = dense_hard @ self.topology_embedding
        topology_prompt = topology_prompt.reshape(batch, length, self.d_state)
        prompt = semantic_prompt + self.topology_prompt_scale * topology_prompt

        sort_key = semantic_ids.to(x.dtype) * (2.0 * length) + topology_rank
        sort_indices = torch.argsort(sort_key, dim=-1)
        reverse_indices = index_reverse(sort_indices)

        projected = self.in_proj(feature)
        projected = projected * torch.sigmoid(self.CPE(projected))
        projected = projected.flatten(2).transpose(1, 2).contiguous()
        sequence = semantic_neighbor(projected, sort_indices)
        sorted_prompt = semantic_neighbor(prompt, sort_indices)

        forward = self.selectiveScan(sequence, sorted_prompt)
        if self.bidirectional:
            backward = self.reverse_selective_scan(
                sequence.flip(1), sorted_prompt.flip(1)).flip(1)
            fusion = torch.sigmoid(self.direction_fusion_logit).view(1, 1, -1)
            scanned = fusion * forward + (1.0 - fusion) * backward
        else:
            scanned = forward
        scanned = self.out_proj(self.out_norm(scanned))
        return semantic_neighbor(scanned, reverse_indices)
