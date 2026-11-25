"""Frequency-topology guided attentive state-space scan.

The semantic token dictionary from MambaIRv2 is retained.  This module only
changes the within-class token order: a small differentiable router selects a
local topology for each non-overlapping block, while all tokens are preserved.
"""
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


def _diagonal_zigzag(size):
    order = []
    for diagonal in range(2 * size - 1):
        points = [(r, diagonal - r) for r in range(size)
                  if 0 <= diagonal - r < size]
        if diagonal % 2:
            points.reverse()
        order.extend(r * size + c for r, c in points)
    return order


def _morton(size):
    bits = max(1, math.ceil(math.log2(size)))

    def code(index):
        r, c = divmod(index, size)
        value = 0
        for bit in range(bits):
            value |= ((c >> bit) & 1) << (2 * bit)
            value |= ((r >> bit) & 1) << (2 * bit + 1)
        return value

    return sorted(range(size * size), key=code)


def _build_permutations(size):
    diagonal = _diagonal_zigzag(size)
    anti_diagonal = [r * size + (size - 1 - c)
                     for index in diagonal for r, c in [divmod(index, size)]]
    return torch.tensor([
        _snake_rows(size),
        _snake_cols(size),
        diagonal,
        anti_diagonal,
        _morton(size),
    ], dtype=torch.long)


class FrequencyTopologyASSM(ASSM):
    """ASSM with frequency-guided, topology-aware within-class ordering.

    The hard route controls the discrete scan order.  A soft route embedding is
    also added to the selective-scan prompt, so the topology router receives
    gradients from the reconstruction loss without an auxiliary label.
    """

    def __init__(self, dim, d_state, input_resolution, num_tokens=64,
                 inner_rank=32, mlp_ratio=1., topology_block_size=16,
                 topology_prompt_scale=0.1):
        super().__init__(dim, d_state, input_resolution, num_tokens,
                         inner_rank, mlp_ratio)
        self.topology_block_size = topology_block_size
        self.num_topologies = 5
        hidden = max(dim // 4, 8)
        self.topology_router = nn.Sequential(
            nn.Linear(5, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.num_topologies),
        )
        self.topology_embedding = nn.Parameter(
            torch.empty(self.num_topologies, d_state))
        nn.init.trunc_normal_(self.topology_embedding, std=0.02)
        self.topology_prompt_scale = nn.Parameter(
            torch.tensor(float(topology_prompt_scale)))
        self.register_buffer(
            'local_permutations', _build_permutations(topology_block_size),
            persistent=False)

    def _block_descriptors(self, x, height, width):
        """Return five directional energy/coherence descriptors per block."""
        batch, _, channels = x.shape
        block = self.topology_block_size
        image = x.view(batch, height, width, channels).mean(dim=-1)
        gx = F.pad(image[:, :, 1:] - image[:, :, :-1], (0, 1, 0, 0))
        gy = F.pad(image[:, 1:, :] - image[:, :-1, :], (0, 0, 0, 1))
        gd1 = F.pad(image[:, 1:, 1:] - image[:, :-1, :-1], (0, 1, 0, 1))
        gd2 = F.pad(image[:, 1:, :-1] - image[:, :-1, 1:], (1, 0, 0, 1))

        def pool(value):
            return F.avg_pool2d(value.abs().unsqueeze(1), block, block).flatten(1)

        ex, ey, ed1, ed2 = pool(gx), pool(gy), pool(gd1), pool(gd2)
        coherence = (ex - ey).abs() / (ex + ey + 1e-6)
        return torch.stack([ex, ey, ed1, ed2, coherence], dim=-1)

    def _topology_rank(self, route_ids, height, width):
        block = self.topology_block_size
        batch = route_ids.shape[0]
        blocks_h, blocks_w = height // block, width // block
        local_order = self.local_permutations[route_ids]
        local_row = torch.div(local_order, block, rounding_mode='floor')
        local_col = local_order.remainder(block)

        block_rows = torch.arange(blocks_h, device=route_ids.device)
        block_cols = torch.arange(blocks_w, device=route_ids.device)
        grid_r, grid_c = torch.meshgrid(block_rows, block_cols, indexing='ij')
        offsets = (grid_r.flatten() * block * width +
                   grid_c.flatten() * block).view(1, -1, 1)
        global_order = offsets + local_row * width + local_col
        global_order = global_order.reshape(batch, height * width)
        rank = torch.empty_like(global_order)
        positions = torch.arange(height * width, device=route_ids.device)
        rank.scatter_(1, global_order, positions.view(1, -1).expand(batch, -1))
        return rank

    def forward(self, x, x_size, token):
        batch, length, channels = x.shape
        height, width = x_size
        block = self.topology_block_size
        if height % block or width % block:
            raise ValueError(
                f'Feature size {(height, width)} must be divisible by topology '
                f'block size {block}.')

        full_embedding = self.embeddingB.weight @ token.weight
        pred_route = self.route(x)
        cls_policy = F.gumbel_softmax(pred_route, hard=True, dim=-1)
        semantic_prompt = torch.matmul(cls_policy, full_embedding)
        semantic_ids = torch.argmax(cls_policy.detach(), dim=-1)

        descriptors = self._block_descriptors(x, height, width)
        topology_logits = self.topology_router(descriptors)
        topology_probs = F.softmax(topology_logits, dim=-1)
        route_ids = topology_probs.detach().argmax(dim=-1)
        topology_rank = self._topology_rank(route_ids, height, width)

        topology_prompt = topology_probs @ self.topology_embedding
        blocks_h, blocks_w = height // block, width // block
        topology_prompt = topology_prompt.view(
            batch, blocks_h, blocks_w, self.d_state)
        topology_prompt = topology_prompt.repeat_interleave(
            block, dim=1).repeat_interleave(block, dim=2)
        topology_prompt = topology_prompt.reshape(batch, length, self.d_state)
        prompt = semantic_prompt + self.topology_prompt_scale * topology_prompt

        sort_key = semantic_ids * length + topology_rank
        x_sort_indices = torch.argsort(sort_key, dim=-1)
        x_sort_indices_reverse = index_reverse(x_sort_indices)

        projected = x.permute(0, 2, 1).reshape(
            batch, channels, height, width).contiguous()
        projected = self.in_proj(projected)
        projected = projected * torch.sigmoid(self.CPE(projected))
        projected = projected.flatten(2).transpose(1, 2).contiguous()

        semantic_x = semantic_neighbor(projected, x_sort_indices)
        y = self.selectiveScan(semantic_x, prompt)
        y = self.out_proj(self.out_norm(y))
        return semantic_neighbor(y, x_sort_indices_reverse)
