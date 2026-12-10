"""Attention Dueling DQN.

tokens [B, T, F]  -> linear embed + positional embedding
                  -> Transformer encoder (multi-head self-attention)
                  -> attention pooling (learned query, weights kept for plots)
concat context    -> shared MLP
                  -> dueling heads:  Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)
"""
import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, num_heads=1, batch_first=True)

    def forward(self, h):
        q = self.query.expand(h.size(0), -1, -1)
        out, w = self.attn(q, h, h, need_weights=True)
        return out.squeeze(1), w.squeeze(1)          # [B,d], [B,T]


class AttentionDuelingDQN(nn.Module):
    def __init__(self, n_tokens, tok_dim, ctx_dim, n_actions,
                 d_model=64, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(tok_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.pool = AttentionPool(d_model)
        self.trunk = nn.Sequential(nn.Linear(d_model + ctx_dim, 128), nn.ReLU(),
                                   nn.Linear(128, 128), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.adv = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_actions))
        self.last_attn = None

    def forward(self, tokens, ctx):
        h = self.encoder(self.embed(tokens) + self.pos)
        z, w = self.pool(h)
        self.last_attn = w.detach()
        z = self.trunk(torch.cat([z, ctx], dim=-1))
        v, a = self.value(z), self.adv(z)
        return v + a - a.mean(dim=-1, keepdim=True)