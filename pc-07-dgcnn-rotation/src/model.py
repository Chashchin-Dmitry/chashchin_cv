from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """Compute k-nearest neighbors in feature space.

    Args:
        x: Tensor of shape (B, C, N).
        k: Number of neighbors.

    Returns:
        idx: LongTensor of shape (B, N, k).
    """
    inner = -2.0 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


def get_graph_feature(x: torch.Tensor, k: int = 20, idx: torch.Tensor | None = None) -> torch.Tensor:
    """Construct edge features [x_j - x_i, x_i] for each point and its k neighbors.

    Args:
        x: Tensor of shape (B, C, N).
        k: Neighborhood size.
        idx: Optional precomputed neighbor indices (B, N, k).

    Returns:
        feature: Tensor of shape (B, 2*C, N, k).
    """
    batch_size, num_dims, num_points = x.size()
    if idx is None:
        idx = knn(x, k=k)

    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = (idx + idx_base).view(-1)

    x_t = x.transpose(2, 1).contiguous()
    feature = x_t.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x_center = x_t.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x_center, x_center), dim=3).permute(0, 3, 1, 2).contiguous()
    return feature


class DGCNNClassifier(nn.Module):
    """Dynamic Graph CNN for 3D point cloud classification (Wang et al., 2019)."""

    def __init__(
        self,
        num_classes: int = 15,
        k: int = 20,
        emb_dims: int = 1024,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.k = k
        self.emb_dims = emb_dims

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(emb_dims)

        self.conv1 = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=1, bias=False),
            self.bn1,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            self.bn2,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            self.bn3,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            self.bn4,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, emb_dims, kernel_size=1, bias=False),
            self.bn5,
            nn.LeakyReLU(negative_slope=0.2),
        )

        self.linear1 = nn.Linear(emb_dims * 2, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=dropout)

        self.linear2 = nn.Linear(512, 256, bias=False)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=dropout)

        self.linear3 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (B, 3, N) or (B, N, 3).
        """
        if x.dim() != 3:
            raise ValueError(f"Expected 3D tensor, got shape {tuple(x.shape)}")
        if x.size(1) != 3 and x.size(2) == 3:
            x = x.transpose(2, 1).contiguous()

        batch_size = x.size(0)
        k_eff = min(self.k, x.size(2))

        x1 = self.conv1(get_graph_feature(x, k=k_eff)).max(dim=-1)[0]
        x2 = self.conv2(get_graph_feature(x1, k=k_eff)).max(dim=-1)[0]
        x3 = self.conv3(get_graph_feature(x2, k=k_eff)).max(dim=-1)[0]
        x4 = self.conv4(get_graph_feature(x3, k=k_eff)).max(dim=-1)[0]

        x_cat = torch.cat((x1, x2, x3, x4), dim=1)
        x_emb = self.conv5(x_cat)

        x_max = F.adaptive_max_pool1d(x_emb, 1).view(batch_size, -1)
        x_avg = F.adaptive_avg_pool1d(x_emb, 1).view(batch_size, -1)
        x_global = torch.cat((x_max, x_avg), dim=1)

        feat = F.leaky_relu(self.bn6(self.linear1(x_global)), negative_slope=0.2)
        feat = self.dp1(feat)
        feat = F.leaky_relu(self.bn7(self.linear2(feat)), negative_slope=0.2)
        feat = self.dp2(feat)
        logits = self.linear3(feat)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
