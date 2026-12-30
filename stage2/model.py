"""Minimal Stage 2 model definition: Multi-Head MoE Sketch-to-SMPL regressor.

Matches the checkpoint architecture of `sketch_body_net_moe_multi_head` (best.pt)
with zero external training dependencies.
"""
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation to 3x3 rotation matrices.

    Based on Zhou et al., "On the Continuity of Rotation Representations in
    Neural Networks", CVPR 2019.

    Args:
        x: Tensor of shape (..., 6) or (B, 144).

    Returns:
        Rotation matrices of shape (N, 3, 3).
    """
    x = x.reshape(-1, 3, 2)
    a1 = x[:, :, 0]
    a2 = x[:, :, 1]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - torch.einsum("bi,bi->b", b1, a2).unsqueeze(-1) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes: int = 1000):
        self.inplanes = 64
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AvgPool2d(7, stride=1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return x.view(x.size(0), -1)


def resnet50(**kwargs) -> ResNet:
    return ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))
        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


@dataclass
class MOEConfig:
    hidden_dim: int
    output_dim: int
    expert_number: int
    top_k: int
    shared_experts_number: int
    dropout_rate: float = 0.2
    intermediate_dim: int = 1024


class MOERegressor(nn.Module):
    def __init__(self, config: MOEConfig):
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.output_dim = config.output_dim
        self.top_k = config.top_k
        self.expert_number = config.expert_number

        self.shared_experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_dim, config.intermediate_dim),
                    nn.ReLU(),
                    nn.Dropout(config.dropout_rate),
                    nn.Linear(config.intermediate_dim, self.output_dim),
                )
                for _ in range(config.shared_experts_number)
            ]
        )

        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_dim, config.intermediate_dim),
                    nn.ReLU(),
                    nn.Dropout(config.dropout_rate),
                    nn.Linear(config.intermediate_dim, self.output_dim),
                )
                for _ in range(config.expert_number)
            ]
        )

        self.router = nn.Sequential(
            nn.Linear(self.hidden_dim, config.intermediate_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.intermediate_dim, config.expert_number),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.router(x)
        _, top_k_indices = torch.topk(router_logits, k=self.top_k, dim=-1)
        mask = torch.zeros_like(router_logits).scatter_(1, top_k_indices, 1.0)
        router_probs = torch.softmax(router_logits, dim=-1) * mask
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        routed_output = (expert_outputs * router_probs.unsqueeze(-1)).sum(dim=1)
        shared_output = sum(shared_expert(x) for shared_expert in self.shared_experts)
        return routed_output + shared_output, router_logits


class Sketch_Body_Net(nn.Module):
    """Multi-head MoE regressor for SMPL pose, shape, and weak-perspective camera."""

    def __init__(self, smpl_mean_params: Optional[str] = None, type: str = "all"):
        super().__init__()
        self.cam_size = 3
        self.pose_size = 144
        self.shape_size = 10
        self.type = type

        self.feature_net = resnet50()
        self.attention = Attention(dim=2048, heads=8, dim_head=64, dropout=0.1)

        self.pose_regressor = MOERegressor(
            MOEConfig(
                hidden_dim=2048,
                output_dim=self.pose_size,
                expert_number=4,
                top_k=2,
                shared_experts_number=2,
                dropout_rate=0.5,
                intermediate_dim=1024,
            )
        )
        self.shape_regressor = MOERegressor(
            MOEConfig(
                hidden_dim=2048,
                output_dim=self.shape_size,
                expert_number=2,
                top_k=1,
                shared_experts_number=1,
                dropout_rate=0.5,
                intermediate_dim=512,
            )
        )
        self.cam_regressor = MOERegressor(
            MOEConfig(
                hidden_dim=2048,
                output_dim=self.cam_size,
                expert_number=2,
                top_k=1,
                shared_experts_number=1,
                dropout_rate=0.5,
                intermediate_dim=256,
            )
        )

        if smpl_mean_params is not None:
            mean_params = np.load(smpl_mean_params)
            init_pose = torch.from_numpy(mean_params["pose"][:]).unsqueeze(0)
            init_shape = torch.from_numpy(mean_params["shape"][:].astype("float32")).unsqueeze(0)
            init_cam = torch.from_numpy(mean_params["cam"]).unsqueeze(0)
        else:
            init_pose = torch.zeros(1, self.pose_size, dtype=torch.float32)
            init_shape = torch.zeros(1, self.shape_size, dtype=torch.float32)
            init_cam = torch.zeros(1, self.cam_size, dtype=torch.float32)

        self.register_buffer("init_pose", init_pose)
        self.register_buffer("init_shape", init_shape)
        self.register_buffer("init_cam", init_cam)

    def forward(
        self,
        x: torch.Tensor,
        init_pose: Optional[torch.Tensor] = None,
        init_shape: Optional[torch.Tensor] = None,
        init_cam: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]
        feature = self.feature_net(x)
        feature = feature + self.attention(feature.unsqueeze(1)).squeeze(1)

        pred_pose, pose_logits = self.pose_regressor(feature)
        pred_shape, _ = self.shape_regressor(feature)
        pred_cam, _ = self.cam_regressor(feature)

        pred_pose = rot6d_to_rotmat(pred_pose).reshape(batch_size, 24, 3, 3)
        return pred_pose, pred_shape, pred_cam, pose_logits


def _torch_load_compat(checkpoint_path: str):
    """Load checkpoint on both PyTorch < 2.6 and >= 2.6."""
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location="cpu")


def load_stage2_model(
    checkpoint_path: str,
    device: Union[str, torch.device] = "cuda",
    smpl_mean_params: Optional[str] = None,
    strict: bool = True,
) -> Sketch_Body_Net:
    """Instantiate Sketch_Body_Net, load weights from checkpoint, and set eval mode."""
    model = Sketch_Body_Net(smpl_mean_params=smpl_mean_params)
    ckpt = _torch_load_compat(checkpoint_path)

    if isinstance(ckpt, dict):
        state_dict = ckpt.get("state_dict") or ckpt.get("model") or ckpt
    else:
        state_dict = ckpt

    # Strip DistributedDataParallel / DataParallel 'module.' prefix if present.
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k[len("module.") :] if k.startswith("module.") else k: v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=strict)
    model.to(device)
    model.eval()
    return model
