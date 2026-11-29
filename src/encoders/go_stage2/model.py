"""Move encoder -> game transformer -> player centroid, trained with GE2E.

Architecture follows McIlroy-Young et al., "Detecting Individual Decision-Making
Style: Exploring Behavioral Stylometry in Chess" (NeurIPS 2021), adapted to Go:

* A residual CNN encodes the position *before* each target move. The move token
  is the concatenation of global-average-pooled features and the feature column
  at the played point, plus a learned point embedding (the "after" state). The
  same feature map feeds an auxiliary next-move policy head, so the encoder is
  pushed towards a human-move-prediction representation from which style is a
  deviation.
* A pre-LN transformer over the move tokens (sinusoidal encoding of the move's
  snapshot time) is mean-pooled into an L2-normalised game embedding.
* A player is the normalised mean of game embeddings. GE2E loss with learnable
  scale/bias and leave-one-out centroids trains the whole stack end to end.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from go_stage1.features import PLANES, SIZE

from .data import NO_MOVE, RANKS

DEFAULT = {"channels": 128, "blocks": 6, "d_model": 256, "layers": 4, "heads": 8, "ff": 1024,
           "embed_dim": 256, "dropout": 0.1, "max_time": 512, "phase_scale": 400.0}


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


def sinusoidal(times, dim, max_time):
    """(B, K) integer times -> (B, K, dim) sinusoidal encoding."""
    t = times.clamp(max=max_time - 1).float().unsqueeze(-1)
    freq = torch.exp(torch.arange(0, dim, 2, device=times.device).float() * (-math.log(10000.0) / dim))
    angles = t * freq
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)[..., :dim]


class PlayerStyleModel(nn.Module):
    def __init__(self, **overrides):
        super().__init__()
        cfg = DEFAULT | overrides
        unknown = set(cfg) - set(DEFAULT)
        if unknown:
            raise ValueError(f"unknown model options: {sorted(unknown)}")
        self.cfg = cfg
        c, d = cfg["channels"], cfg["d_model"]
        self.conv_in = nn.Conv2d(PLANES + 1, c, 3, padding=1, bias=False)  # + phase plane
        self.bn_in = nn.BatchNorm2d(c)
        self.blocks = nn.Sequential(*[ResidualBlock(c) for _ in range(cfg["blocks"])])
        self.policy_conv = nn.Conv2d(c, 2, 1)
        self.policy_fc = nn.Linear(2 * SIZE * SIZE, SIZE * SIZE)
        self.point_embed = nn.Embedding(SIZE * SIZE + 1, d)
        self.token_proj = nn.Linear(2 * c, d)
        self.token_norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, cfg["heads"], cfg["ff"], cfg["dropout"],
                                           activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg["embed_dim"])
        self.rank_head = nn.Linear(cfg["embed_dim"], len(RANKS))

    def encode_moves(self, planes, points, times):
        """(B, K, 17, 19, 19) uint8, (B, K), (B, K) -> tokens (B, K, d), policy logits (B*K, 361)."""
        b, k = points.shape
        x = planes.reshape(b * k, PLANES, SIZE, SIZE).float()
        phase = (times.reshape(b * k, 1, 1, 1).float() / self.cfg["phase_scale"]).clamp(max=1.5)
        x = torch.cat([x, phase.expand(-1, 1, SIZE, SIZE)], dim=1)
        feat = self.blocks(F.relu(self.bn_in(self.conv_in(x))))  # (B*K, C, 19, 19)
        policy = self.policy_fc(F.relu(self.policy_conv(feat)).flatten(1))
        flat = feat.flatten(2)  # (B*K, C, 361)
        safe = points.reshape(-1).clamp(max=SIZE * SIZE - 1)
        at_point = flat.gather(2, safe.view(-1, 1, 1).expand(-1, flat.size(1), 1)).squeeze(2)
        token = self.token_proj(torch.cat([flat.mean(2), at_point], dim=1))
        token = token.view(b, k, -1) + self.point_embed(points)
        return self.token_norm(token), policy

    def forward(self, planes, points, times, mask):
        """Return (game embeddings (B, E), policy logits (B*K, 361), rank logits (B, 10))."""
        tokens, policy = self.encode_moves(planes, points, times)
        tokens = tokens + sinusoidal(times, tokens.size(-1), self.cfg["max_time"])
        # A game without any move would make every key padding (NaN softmax); let it
        # attend to its first pad token instead. Its pooled vector stays zero.
        attend = mask.clone()
        attend[:, 0] |= ~mask.any(1)
        out = self.transformer(tokens, src_key_padding_mask=~attend)
        out = self.final_norm(out)
        weights = mask.float().unsqueeze(-1)
        pooled = (out * weights).sum(1) / weights.sum(1).clamp(min=1.0)
        embedding = F.normalize(self.head(pooled), dim=-1)
        return embedding, policy, self.rank_head(embedding)


class GE2ELoss(nn.Module):
    """Generalized end-to-end loss (Wan et al. 2018) with leave-one-out centroids."""

    def __init__(self, init_w=10.0, init_b=-5.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(float(init_w)))
        self.b = nn.Parameter(torch.tensor(float(init_b)))

    def similarity(self, emb):
        """emb (N, M, E) normalised -> scaled similarity (N, M, N)."""
        n, m, _ = emb.shape
        centroids = F.normalize(emb.mean(1), dim=-1)  # (N, E)
        sim = torch.einsum("nme,ke->nmk", emb, centroids)
        if m > 1:
            loo = F.normalize((emb.sum(1, keepdim=True) - emb) / (m - 1), dim=-1)
            own = (emb * loo).sum(-1)  # (N, M)
            eye = torch.eye(n, device=emb.device, dtype=torch.bool).unsqueeze(1).expand(n, m, n)
            sim = torch.where(eye, own.unsqueeze(-1).expand(n, m, n), sim)
        return self.w.clamp(min=1e-3) * sim + self.b

    def forward(self, emb):
        n, m, _ = emb.shape
        sim = self.similarity(emb).reshape(n * m, n)
        labels = torch.arange(n, device=emb.device).repeat_interleave(m)
        loss = F.cross_entropy(sim, labels)
        accuracy = (sim.argmax(1) == labels).float().mean()
        return loss, accuracy


def auxiliary_losses(policy, points, mask, rank_logits, ranks):
    """Next-move policy CE on valid moves and rank CE on games with a known rank."""
    valid = mask.reshape(-1)
    target = points.reshape(-1)
    policy_loss = F.cross_entropy(policy[valid], target[valid]) if valid.any() else policy.sum() * 0
    known = ranks >= 0
    rank_loss = F.cross_entropy(rank_logits[known], ranks[known]) if known.any() else rank_logits.sum() * 0
    return policy_loss, rank_loss
