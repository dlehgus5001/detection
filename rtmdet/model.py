# Copyright (c) OpenMMLab. All rights reserved.
"""PyTorch RTMDet with the CSPNeXt and separate-BN head from MMDetection."""

import math

import torch
from torch import nn


class ConvBN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, *, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel, stride, kernel // 2, groups=groups, bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DepthwiseConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depthwise_conv = ConvBN(channels, channels, 5, groups=channels)
        self.pointwise_conv = ConvBN(channels, channels, 1)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1)
        self.act = nn.Hardsigmoid(inplace=True)

    def forward(self, x):
        return x * self.act(self.fc(self.global_avgpool(x)))


class CSPNeXtBlock(nn.Module):
    def __init__(self, channels, add_identity):
        super().__init__()
        self.conv1 = ConvBN(channels, channels, 3)
        self.conv2 = DepthwiseConv(channels)
        self.add_identity = add_identity

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return y + x if self.add_identity else y


class CSPLayer(nn.Module):
    def __init__(self, in_channels, out_channels, blocks, *, add_identity=False, attention=False):
        super().__init__()
        hidden = out_channels // 2
        self.main_conv = ConvBN(in_channels, hidden, 1)
        self.short_conv = ConvBN(in_channels, hidden, 1)
        self.blocks = nn.Sequential(*(CSPNeXtBlock(hidden, add_identity) for _ in range(blocks)))
        self.attention = ChannelAttention(2 * hidden) if attention else nn.Identity()
        self.final_conv = ConvBN(2 * hidden, out_channels, 1)

    def forward(self, x):
        main = self.blocks(self.main_conv(x))
        shortcut = self.short_conv(x)
        return self.final_conv(self.attention(torch.cat((main, shortcut), dim=1)))


class SPPBottleneck(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvBN(channels, channels // 2, 1)
        self.poolings = nn.ModuleList(nn.MaxPool2d(kernel, stride=1, padding=kernel // 2) for kernel in (5, 9, 13))
        self.conv2 = ConvBN(2 * channels, channels, 1)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x, *(pool(x) for pool in self.poolings)], dim=1))


class CSPNeXt(nn.Module):
    def __init__(self, channels, depths):
        super().__init__()
        stem = channels[0]
        self.stem = nn.Sequential(
            ConvBN(3, stem // 2, 3, stride=2),
            ConvBN(stem // 2, stem // 2, 3),
            ConvBN(stem // 2, stem, 3),
        )
        for index, (in_channels, out_channels, blocks) in enumerate(zip(channels, channels[1:], depths), 1):
            layers = [ConvBN(in_channels, out_channels, 3, stride=2)]
            if index == 4:
                layers.append(SPPBottleneck(out_channels))
            layers.append(CSPLayer(out_channels, out_channels, blocks, add_identity=index != 4, attention=True))
            self.add_module(f"stage{index}", nn.Sequential(*layers))

    def forward(self, x):
        x = self.stage1(self.stem(x))
        small = self.stage2(x)
        medium = self.stage3(small)
        large = self.stage4(medium)
        return small, medium, large


class CSPNeXtPAFPN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        pairs = list(zip(channels, channels[1:]))
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.reduce_layers = nn.ModuleList(ConvBN(high, low, 1) for low, high in reversed(pairs))
        self.top_down_blocks = nn.ModuleList(CSPLayer(2 * low, low, 1) for low, _ in reversed(pairs))
        self.downsamples = nn.ModuleList(ConvBN(low, low, 3, stride=2) for low, _ in pairs)
        self.bottom_up_blocks = nn.ModuleList(CSPLayer(2 * low, high, 1) for low, high in pairs)
        self.out_convs = nn.ModuleList(ConvBN(channels_at_level, channels[0], 3) for channels_at_level in channels)

    def forward(self, features):
        top_down = [features[-1]]
        for previous, reduce, block in zip(reversed(features[:-1]), self.reduce_layers, self.top_down_blocks):
            reduced = reduce(top_down[0])
            top_down[0] = reduced
            top_down.insert(0, block(torch.cat((self.upsample(reduced), previous), dim=1)))

        outputs = [top_down[0]]
        for higher, downsample, block in zip(top_down[1:], self.downsamples, self.bottom_up_blocks):
            outputs.append(block(torch.cat((downsample(outputs[-1]), higher), dim=1)))
        return tuple(conv(feature) for conv, feature in zip(self.out_convs, outputs))


class RTMDetSepBNHead(nn.Module):
    strides = (8, 16, 32)

    def __init__(self, channels, num_classes):
        super().__init__()
        self.cls_convs = self.make_towers(channels)
        self.reg_convs = self.make_towers(channels)
        self.rtm_cls = nn.ModuleList(nn.Conv2d(channels, num_classes, 1) for _ in self.strides)
        self.rtm_reg = nn.ModuleList(nn.Conv2d(channels, 4, 1) for _ in self.strides)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, std=0.01)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        for layer in self.rtm_cls:
            nn.init.constant_(layer.bias, -math.log(99))

    def make_towers(self, channels):
        towers = nn.ModuleList(
            nn.Sequential(ConvBN(channels, channels, 3), ConvBN(channels, channels, 3))
            for _ in self.strides
        )
        for tower in list(towers)[1:]:
            for layer, shared in zip(tower, towers[0]):
                layer.conv = shared.conv
        return towers

    def forward(self, features):
        scores, distances = [], []
        for index, (feature, stride) in enumerate(zip(features, self.strides)):
            scores.append(self.rtm_cls[index](self.cls_convs[index](feature)))
            distances.append(self.rtm_reg[index](self.reg_convs[index](feature)).float() * stride)
        return scores, distances


class RTMDetModel(nn.Module):
    def __init__(self, num_classes, channels, depths):
        super().__init__()
        self.backbone = CSPNeXt(channels, depths)
        self.neck = CSPNeXtPAFPN(channels[2:])
        self.bbox_head = RTMDetSepBNHead(channels[2], num_classes)

    def forward(self, x):
        return self.bbox_head(self.neck(self.backbone(x)))
