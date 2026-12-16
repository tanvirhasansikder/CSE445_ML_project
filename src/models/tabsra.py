"""TabSRALinear baseline (Amekoe et al., 2024, Neural Computing and Applications)."""
import torch
import torch.nn as nn


class SRABlock(nn.Module):
    """One self-attention gate block: produces a_i(x) in [0,1] per feature,
    via query/key self-attention over the p input features."""
    def __init__(self, n_features, d_k=16, dropout=0.1):
        super().__init__()
        self.n_features = n_features
        self.d_k = d_k
        self.key_proj = nn.Sequential(nn.Linear(n_features, n_features * d_k), nn.ReLU())
        self.query_proj = nn.Sequential(nn.Linear(n_features, n_features * d_k), nn.ReLU())
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B = x.shape[0]
        K = self.key_proj(x).view(B, self.n_features, self.d_k)
        Q = self.query_proj(x).view(B, self.n_features, self.d_k)
        scores = (K * Q).sum(dim=-1) / self.d_k        # (B, n_features)
        a = torch.sigmoid(scores)                       # per-feature gate, independent (NOT softmax)
        a = self.dropout(a)
        return a


class TabSRALinear(nn.Module):
    """y = sum_h sum_i beta_i^h * a_i^h(x) * x_i  + bias   (ensemble of H SRA blocks)"""
    def __init__(self, n_features, d_k=16, n_ensemble=2, dropout=0.1):
        super().__init__()
        self.n_features = n_features
        self.n_ensemble = n_ensemble
        self.sra_blocks = nn.ModuleList([SRABlock(n_features, d_k, dropout) for _ in range(n_ensemble)])
        self.beta = nn.ModuleList([nn.Linear(n_features, 1, bias=(h == 0)) for h in range(n_ensemble)])

    def forward(self, x):
        y_total = 0
        all_gated = []
        for h in range(self.n_ensemble):
            a = self.sra_blocks[h](x)          # (B, n_features)
            gated = a * x                       # (B, n_features)
            y_h = self.beta[h](gated).squeeze(-1)
            y_total = y_total + y_h
            all_gated.append(gated)
        return y_total, all_gated

    def feature_contributions(self, x):
        """Exact per-sample, per-feature contribution: beta_i^h * a_i^h(x) * x_i, summed over h.
        These sum EXACTLY to (y_pred - bias)."""
        with torch.no_grad():
            total_contrib = torch.zeros(x.shape[0], self.n_features, device=x.device)
            for h in range(self.n_ensemble):
                a = self.sra_blocks[h](x)
                gated = a * x
                w = self.beta[h].weight.squeeze(0)   # (n_features,)
                total_contrib += gated * w
            return total_contrib
