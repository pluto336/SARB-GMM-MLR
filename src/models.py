import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

BACKBONE_FREEZE_GROUPS = ["conv1", "bn1", "layer1", "layer2"]


class SARBModel(nn.Module):
    """Simplified SARB-style network for partial-label multi-label recognition.

    Components:
      * ResNet-50 backbone (early stages optionally frozen)
      * image feature projection into a d-dim visual space
      * semantic decoupling: class-specific semantic representation
        s_c = h * e_c (element-wise modulation by learnable class embeddings)
      * shared classifier mapping each semantic representation to a logit
      * projection head producing L2-normalized embeddings for SupCon
      * learnable blending coefficients alpha (ILRB) and beta (PLRB)
    """

    def __init__(self, num_classes=20, feat_dim=512, proj_dim=128, dropout=0.3, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet50(weights=weights)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        for name, param in backbone.named_parameters():
            if name.split(".")[0] in BACKBONE_FREEZE_GROUPS:
                param.requires_grad = False

        self.visual_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2048, feat_dim),
            nn.ReLU(inplace=True),
        )
        self.class_embeds = nn.Parameter(torch.randn(num_classes, feat_dim) * 0.02)
        self.classifier = nn.Linear(feat_dim, 1)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.proj_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, proj_dim),
        )
        self.alpha_logit = nn.Parameter(torch.zeros(1))  # ILRB blending coefficient
        self.beta_logit = nn.Parameter(torch.zeros(1))   # PLRB blending coefficient

    def encode(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x, return_aux=False):
        v = self.encode(x)
        h = self.visual_proj(v)                                # [B, d]
        s = h.unsqueeze(1) * self.class_embeds.unsqueeze(0)   # [B, C, d]
        logits = self.classifier(s).squeeze(-1) + self.class_bias.unsqueeze(0)  # [B, C]
        if not return_aux:
            return logits
        z = F.normalize(self.proj_head(s), dim=-1)             # [B, C, P]
        return logits, s, z

    def classify_semantic(self, s, cls_idx):
        """Classify semantic representations s: [N, d] with per-class bias -> [N] logits."""
        return self.classifier(s).squeeze(-1) + self.class_bias[cls_idx]

    @property
    def alpha(self):
        return torch.sigmoid(self.alpha_logit)

    @property
    def beta(self):
        return torch.sigmoid(self.beta_logit)

    def trainable_parameter_groups(self, lr_backbone, lr_head, weight_decay=1e-4):
        backbone_params, head_params = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith(("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")):
                backbone_params.append(param)
            else:
                head_params.append(param)
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]
