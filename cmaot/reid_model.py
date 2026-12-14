"""Appearance (Re-ID) network shared by all camera agents: ResNet-18 backbone + BNNeck embedding."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ReIDNet(nn.Module):
    def __init__(self, num_ids, dim=256, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        r.layer4[0].conv1.stride = (1, 1)  # last-stride=1: keeps spatial detail for small 64x128 player crops
        r.layer4[0].downsample[0].stride = (1, 1)
        self.backbone = nn.Sequential(*list(r.children())[:-2])
        self.reduce = nn.Linear(512, dim)
        self.bnneck = nn.BatchNorm1d(dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(dim, num_ids, bias=False)

    def forward(self, x):
        f = self.backbone(x)
        f = F.adaptive_avg_pool2d(f, 1).flatten(1) + F.adaptive_max_pool2d(f, 1).flatten(1)
        feat = self.reduce(f)  # used by the triplet loss
        bn = self.bnneck(feat)
        if self.training:
            return feat, self.classifier(bn)
        return F.normalize(bn, dim=1)  # inference embedding for agents


def batch_hard_triplet(feat, labels, margin=0.3):
    d = torch.cdist(feat, feat)
    same = labels[:, None] == labels[None, :]
    hardest_pos = (d * same).max(1).values
    hardest_neg = (d + 1e5 * same).min(1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean()


if __name__ == "__main__":  # self-check
    m = ReIDNet(10, pretrained=False)
    feat, logits = m(torch.randn(8, 3, 128, 64))
    assert feat.shape == (8, 256) and logits.shape == (8, 10)
    l = batch_hard_triplet(feat, torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]))
    assert l.item() >= 0
    m.eval()
    e = m(torch.randn(2, 3, 128, 64))
    assert torch.allclose(e.norm(dim=1), torch.ones(2), atol=1e-4)
    print("reid_model OK")
