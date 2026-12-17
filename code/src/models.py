"""Small neural networks: a CNN classifier and a tiny U-Net segmenter (PyTorch, CPU-friendly)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SmallCNN(nn.Module):
    """3 conv blocks (32-64-128 filters), global average pooling, 12 outputs. About 290k parameters."""
    def __init__(self, in_ch=1, n_classes=12):
        super().__init__()
        self.b1, self.b2, self.b3 = block(in_ch, 32), block(32, 64), block(64, 128)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        x = F.max_pool2d(self.b1(x), 2)
        x = F.max_pool2d(self.b2(x), 2)
        x = self.b3(x).mean(dim=(2, 3))
        return self.fc(self.drop(x))


class TinyUNet(nn.Module):
    """Encoder-decoder with skip connections, 2 down / 2 up. 40x24 -> 20x12 -> 10x6 and back."""
    def __init__(self, c=16):
        super().__init__()
        self.e1, self.e2, self.mid = block(1, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2), block(4 * c, 2 * c)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2), block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        m = self.mid(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(m), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.use_deterministic_algorithms(False)


def to_input(R):
    """Clip relative temperature to [-5, 15] and scale, so every network sees the same range."""
    return np.clip(R, -5, 15) / 5.0
