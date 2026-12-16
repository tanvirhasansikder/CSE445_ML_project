"""StablePFN: the project's proposed model (model, loss and training loop).

Code is taken unchanged from the Colab notebook; only file paths were changed.
"""
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


class StablePFN(nn.Module):

    def __init__(self,
                 n_features=22,
                 embedding_dim=128,
                 n_heads=4,
                 n_transformer_blocks=2,
                 ffn_hidden=256,
                 dropout=0.1,
                 device='cpu'):
        super().__init__()

        self.n_features = n_features
        self.embedding_dim = embedding_dim
        self.device = device

        #   COMPONENT 1: Input Embedding Layer
        self.input_embedding = nn.Linear(1, embedding_dim)

        #   COMPONENT 2: Feature ID Embeddings
        self.feature_id_embedding = nn.Embedding(n_features, embedding_dim)

        #   COMPONENT 3: Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=n_heads,
            dim_feedforward=ffn_hidden,
            dropout=dropout,
            batch_first=True,
            activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_transformer_blocks
        )

        #   COMPONENT 4: Discovery Branch (Markov-boundary gate per feature)
        self.discovery_projection = nn.Linear(embedding_dim, 1)

        #   COMPONENT 5: Decoupling Branch
        self.decoupling_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(embedding_dim // 2, 1)
        )

        #   COMPONENT 6: Prediction Branch
        self.prediction_head = nn.Sequential(
            nn.Linear(embedding_dim, ffn_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, ffn_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden // 2, 1)
        )

        self.layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        #   STEP 1 & 2: Embed input features + Feature IDs
        x_token_embeddings = []
        for i in range(self.n_features):
            feat_val = x[:, i].unsqueeze(-1)
            feat_embed = self.input_embedding(feat_val)
            x_token_embeddings.append(feat_embed)

        x_tokens = torch.stack(x_token_embeddings, dim=1)  # (batch_size, n_features, embedding_dim)

        feature_ids = torch.arange(self.n_features, device=self.device)
        feature_embeddings = self.feature_id_embedding(feature_ids)  # (n_features, embedding_dim)
        x_tokens = x_tokens + feature_embeddings.unsqueeze(0)

        x_tokens = self.layer_norm(x_tokens)

        #   STEP 3: Discovery Branch -- score each token BEFORE attention mixes them
        mb_scores_logits = self.discovery_projection(x_tokens)   # (batch_size, n_features, 1)
        mb_scores = torch.sigmoid(mb_scores_logits.squeeze(-1))  # (batch_size, n_features)
        mb_scores_global = mb_scores.mean(dim=0)                 # (n_features,)
        mb_logits_global = mb_scores_logits.squeeze(-1).mean(dim=0)  # (n_features,) -- for L_logit_l2

        # Gate the RAW tokens before self-attention so a feature whose gate is ~0
        # is genuinely excluded from the other tokens' representations.
        gated_tokens = x_tokens * mb_scores.unsqueeze(-1)  # (batch_size, n_features, embedding_dim)

        #   STEP 4: Transformer (operates on the already-gated tokens)
        transformer_out = self.transformer_encoder(gated_tokens)  # (batch_size, n_features, embedding_dim)
        pooled = transformer_out.mean(dim=1)                      # (batch_size, embedding_dim)

        #   STEP 5: Decoupling Branch
        sample_weights_logits = self.decoupling_head(pooled)  # (batch_size, 1)
        sample_weights = torch.softmax(sample_weights_logits.squeeze(-1), dim=-1)  # (batch_size,)

        #   STEP 6: Prediction Branch
        y_pred = self.prediction_head(pooled).squeeze(-1)  # (batch_size,)

        return y_pred, mb_scores_global, sample_weights, mb_logits_global

    def predict_with_masking(self, x, threshold=0.5):
        """Hard-mask the raw input features whose global MB score is below threshold, then re-predict."""
        with torch.no_grad():
            _, mb_scores, _, _ = self.forward(x)
        mb_mask = (mb_scores >= threshold).float()
        x_masked = x * mb_mask.unsqueeze(0)
        y_masked, _, _, _ = self.forward(x_masked)
        return y_masked, mb_scores, mb_mask


class StablePFNLoss(nn.Module):
    def __init__(self, lambda1=0.1, lambda2=2.0, lambda3=1.0, lambda4=0.5, lambda5=0.01):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2   # weight on L_mb -- set per-epoch by the annealing schedule in train_model
        self.lambda3 = lambda3
        self.lambda4 = lambda4   # sparsity pressure
        self.lambda5 = lambda5   # logit-L2, keeps gates from saturating out of reach of lambda4

    def forward(self, y_pred, y_true, mb_scores, sample_weights, mb_scores_logits):
        # L_pred: sample-weighted regression loss
        per_sample_se = (y_pred - y_true) ** 2
        L_pred = (sample_weights * per_sample_se).sum()

        # L_w: entropy regularization on the sample weights
        eps = 1e-8
        L_w = -(sample_weights * torch.log(sample_weights + eps)).sum()

        # L_mb: MB discovery regularization (push scores away from 0.5, towards a decision)
        L_mb = torch.mean(4 * mb_scores * (1 - mb_scores))

        # L_sparsity: penalizes keeping many features "on", forcing real trade-offs
        L_sparsity = mb_scores.mean()

        # L_logit_l2: direct penalty on the pre-sigmoid logits so the gradient
        # never fully vanishes even once a gate has saturated near 0 or 1.
        L_logit_l2 = torch.mean(mb_scores_logits ** 2)

        total_loss = (self.lambda1 * L_w + self.lambda2 * L_mb
                      + self.lambda3 * L_pred + self.lambda4 * L_sparsity
                      + self.lambda5 * L_logit_l2)

        return total_loss, L_pred, L_w, L_mb, L_sparsity, L_logit_l2


def train_epoch(model, train_loader, optimizer, loss_fn, device):
    """Train for one epoch"""
    model.train()
    sums = dict(total=0.0, pred=0.0, w=0.0, mb=0.0, sparsity=0.0, logit_l2=0.0)

    for X_batch, y_batch in tqdm(train_loader, desc="Training", leave=False):
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        y_pred, mb_scores, sample_weights, mb_scores_logits = model(X_batch)
        total, L_pred, L_w, L_mb, L_sparsity, L_logit_l2 = loss_fn(
            y_pred, y_batch, mb_scores, sample_weights, mb_scores_logits
        )

        optimizer.zero_grad()
        total.backward()
        optimizer.step()

        for k, v in zip(sums, (total, L_pred, L_w, L_mb, L_sparsity, L_logit_l2)):
            sums[k] += v.item()

    n_batches = len(train_loader)
    return {k: v / n_batches for k, v in sums.items()}


def validate(model, val_loader, loss_fn, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    y_preds = []
    y_trues = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred, mb_scores, sample_weights, mb_scores_logits = model(X_batch)
            total, _, _, _, _, _ = loss_fn(y_pred, y_batch, mb_scores, sample_weights, mb_scores_logits)
            total_loss += total.item()

            y_preds.append(y_pred.cpu().numpy())
            y_trues.append(y_batch.cpu().numpy())

    y_preds = np.concatenate(y_preds)
    y_trues = np.concatenate(y_trues)

    mse = np.mean((y_preds - y_trues) ** 2)
    mae = np.mean(np.abs(y_preds - y_trues))

    return {
        'loss': total_loss / len(val_loader),
        'mse': mse,
        'mae': mae
    }, y_preds, y_trues


def train_model(model, train_loader, val_loader, optimizer, scheduler, loss_fn,
                device, n_epochs=100, patience=15, checkpoint_path='best_stablepfn.pt',
                lambda2_target=2.0, warmup_epochs=5, anneal_epochs=15):
    """Full training loop with early stopping and lambda2 (MB-extremeness) annealing.

    For the first `warmup_epochs`, loss_fn.lambda2 is held at 0. It then ramps
    linearly up to `lambda2_target` over the next `anneal_epochs`, and stays there.
    """
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(n_epochs):
        if epoch < warmup_epochs:
            loss_fn.lambda2 = 0.0
        else:
            frac = min(1.0, (epoch - warmup_epochs) / max(1, anneal_epochs))
            loss_fn.lambda2 = lambda2_target * frac

        train_metrics = train_epoch(model, train_loader, optimizer, loss_fn, device)
        train_losses.append(train_metrics['total'])

        val_metrics, _, _ = validate(model, val_loader, loss_fn, device)
        val_losses.append(val_metrics['loss'])

        scheduler.step()

        print(f"Epoch {epoch+1}/{n_epochs}  (lambda2={loss_fn.lambda2:.3f})")
        print(f"  Train Loss: {train_metrics['total']:.4f} "
              f"(Pred: {train_metrics['pred']:.4f}, W: {train_metrics['w']:.4f}, "
              f"MB: {train_metrics['mb']:.4f}, Sparsity: {train_metrics['sparsity']:.4f}, "
              f"LogitL2: {train_metrics['logit_l2']:.4f})")
        print(f"  Val Loss: {val_metrics['loss']:.4f}, MSE: {val_metrics['mse']:.4f}, MAE: {val_metrics['mae']:.4f}")

        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

    return train_losses, val_losses
