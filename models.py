from typing import List

import torch
import torch.nn as nn


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class UNetDown(nn.Module):
    def __init__(self, in_size: int, out_size: int, normalize: bool = True, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = [nn.Conv2d(in_size, out_size, 4, stride=2, padding=1, bias=not normalize)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_size))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUp(nn.Module):
    def __init__(self, in_size: int, out_size: int, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = [
            nn.ConvTranspose2d(in_size, out_size, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_size),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.model(x)
        x = torch.cat([x, skip], 1)
        return x


class UNetGenerator(nn.Module):
    """
    U-Net generator from the pix2pix paper.
    """

    def __init__(self, input_nc: int = 3, output_nc: int = 3, ngf: int = 64):
        super().__init__()
        self.down1 = UNetDown(input_nc, ngf, normalize=False)  # 128
        self.down2 = UNetDown(ngf, ngf * 2)  # 64
        self.down3 = UNetDown(ngf * 2, ngf * 4)  # 32
        self.down4 = UNetDown(ngf * 4, ngf * 8)  # 16
        self.down5 = UNetDown(ngf * 8, ngf * 8)  # 8
        self.down6 = UNetDown(ngf * 8, ngf * 8)  # 4
        self.down7 = UNetDown(ngf * 8, ngf * 8)  # 2
        self.down8 = UNetDown(ngf * 8, ngf * 8, normalize=False)  # 1

        self.up1 = UNetUp(ngf * 8, ngf * 8, dropout=0.5)
        self.up2 = UNetUp(ngf * 16, ngf * 8, dropout=0.5)
        self.up3 = UNetUp(ngf * 16, ngf * 8, dropout=0.5)
        self.up4 = UNetUp(ngf * 16, ngf * 8)
        self.up5 = UNetUp(ngf * 16, ngf * 4)
        self.up6 = UNetUp(ngf * 8, ngf * 2)
        self.up7 = UNetUp(ngf * 4, ngf)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(ngf * 2, output_nc, 4, stride=2, padding=1),
            nn.Tanh(),
        )

        self.apply(weights_init)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        bottleneck = self.down8(d7)

        u1 = self.up1(bottleneck, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)
        return self.final(u7)


class PatchDiscriminator(nn.Module):
    """
    70x70 PatchGAN discriminator.
    """

    def __init__(self, input_nc: int = 3, output_nc: int = 3, ndf: int = 64):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(input_nc + output_nc, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        def block(in_f, out_f, stride=2):
            return [
                nn.Conv2d(in_f, out_f, 4, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_f),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        layers += block(ndf, ndf * 2)
        layers += block(ndf * 2, ndf * 4)
        layers += block(ndf * 4, ndf * 8, stride=1)
        layers.append(nn.Conv2d(ndf * 8, 1, 4, stride=1, padding=1))

        self.model = nn.Sequential(*layers)
        self.apply(weights_init)

    def forward(self, x, y):
        # x: condition (label), y: target or generated
        return self.model(torch.cat([x, y], dim=1))


class GANLoss(nn.Module):
    """
    Adversarial loss with optional label smoothing.
    """

    def __init__(self):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss()

    def get_labels(self, pred: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        return torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        labels = self.get_labels(prediction, target_is_real)
        return self.loss(prediction, labels)
