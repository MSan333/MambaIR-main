"""Translation-consistent local-structure state-space scan (TC-LSS)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.archs.mambairv2light_arch import ASSM, index_reverse, semantic_neighbor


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
    """ASSM using two cyclic block origins and a shared bidirectional scan.

    The two origin-dependent topology ranks are fused before sorting.  This
    removes the single fixed block grid used by v1 and exposes a differentiable
    agreement loss.  Evaluation uses argmax routes (no Gumbel noise), which is
    required for reproducible benchmark scores.
    """

    def __init__(self, dim, d_state, input_resolution, num_tokens=64,
                 inner_rank=32, mlp_ratio=1., block_size=16,
                 prompt_scale=0.1, bidirectional=True):
        super().__init__(dim, d_state, input_resolution, num_tokens,
                         inner_rank, mlp_ratio)
        self.block_size = int(block_size)
        self.shift_size = self.block_size // 2
        self.num_topologies = 5
        self.bidirectional = bool(bidirectional)
        hidden = max(dim // 4, 8)
        self.topology_router = nn.Sequential(
            nn.Linear(5, hidden), nn.GELU(),
            nn.Linear(hidden, self.num_topologies))
        self.topology_embedding = nn.Parameter(
            torch.empty(self.num_topologies, d_state))
        nn.init.trunc_normal_(self.topology_embedding, std=0.02)
        self.topology_prompt_scale = nn.Parameter(
            torch.tensor(float(prompt_scale)))
        self.register_buffer('local_permutations',
                             _permutations(self.block_size), persistent=False)
        self.last_consistency_loss = None

    def _route(self, logits):
        if self.training:
            return F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
        ids = logits.argmax(dim=-1)
        return F.one_hot(ids, num_classes=logits.shape[-1]).to(logits.dtype)

    def _descriptors(self, image):
        block = self.block_size
        gx = F.pad(image[:, :, 1:] - image[:, :, :-1], (0, 1, 0, 0))
        gy = F.pad(image[:, 1:, :] - image[:, :-1, :], (0, 0, 0, 1))
        gd1 = F.pad(image[:, 1:, 1:] - image[:, :-1, :-1], (0, 1, 0, 1))
        gd2 = F.pad(image[:, 1:, :-1] - image[:, :-1, 1:], (1, 0, 0, 1))

        def pool(value):
            return F.avg_pool2d(value.abs().unsqueeze(1), block, block).flatten(1)

        ex, ey, ed1, ed2 = pool(gx), pool(gy), pool(gd1), pool(gd2)
        coherence = (ex - ey).abs() / (ex + ey + 1e-6)
        return torch.stack([ex, ey, ed1, ed2, coherence], dim=-1)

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

    def _partition(self, image, shift):
        batch, height, width = image.shape
        shifted = torch.roll(image, shifts=(-shift, -shift), dims=(1, 2))
        logits = self.topology_router(self._descriptors(shifted))
        policy = self._route(logits)
        route_ids = policy.detach().argmax(dim=-1)
        rank = self._rank(route_ids, height, width).view(batch, height, width)

        blocks_h, blocks_w = height // self.block_size, width // self.block_size
        dense_policy = policy.view(batch, blocks_h, blocks_w, self.num_topologies)
        dense_policy = dense_policy.repeat_interleave(self.block_size, 1)
        dense_policy = dense_policy.repeat_interleave(self.block_size, 2)
        if shift:
            rank = torch.roll(rank, shifts=(shift, shift), dims=(1, 2))
            dense_policy = torch.roll(
                dense_policy, shifts=(shift, shift), dims=(1, 2))
        return rank.flatten(1), dense_policy

    def forward(self, x, x_size, token):
        batch, length, channels = x.shape
        height, width = x_size
        if height % self.block_size or width % self.block_size:
            raise ValueError(
                f'Feature size {(height, width)} must be divisible by '
                f'TC-LSS block size {self.block_size}.')

        full_embedding = self.embeddingB.weight @ token.weight
        semantic_policy = self._route(self.route(x))
        semantic_ids = semantic_policy.detach().argmax(dim=-1)
        semantic_prompt = semantic_policy @ full_embedding

        image = x.view(batch, height, width, channels).mean(dim=-1)
        rank_0, policy_0 = self._partition(image, 0)
        rank_1, policy_1 = self._partition(image, self.shift_size)
        topology_rank = 0.5 * (rank_0.to(x.dtype) + rank_1.to(x.dtype))
        dense_policy = 0.5 * (policy_0 + policy_1)
        self.last_consistency_loss = F.smooth_l1_loss(policy_0, policy_1)

        topology_prompt = dense_policy @ self.topology_embedding
        topology_prompt = topology_prompt.reshape(batch, length, self.d_state)
        prompt = semantic_prompt + self.topology_prompt_scale * topology_prompt

        sort_key = semantic_ids.to(x.dtype) * (2.0 * length) + topology_rank
        sort_indices = torch.argsort(sort_key, dim=-1)
        reverse_indices = index_reverse(sort_indices)

        projected = x.permute(0, 2, 1).reshape(
            batch, channels, height, width).contiguous()
        projected = self.in_proj(projected)
        projected = projected * torch.sigmoid(self.CPE(projected))
        projected = projected.flatten(2).transpose(1, 2).contiguous()
        sequence = semantic_neighbor(projected, sort_indices)
        sorted_prompt = semantic_neighbor(prompt, sort_indices)

        forward = self.selectiveScan(sequence, sorted_prompt)
        if self.bidirectional:
            backward = self.selectiveScan(
                sequence.flip(1), sorted_prompt.flip(1)).flip(1)
            scanned = 0.5 * (forward + backward)
        else:
            scanned = forward
        scanned = self.out_proj(self.out_norm(scanned))
        return semantic_neighbor(scanned, reverse_indices)
