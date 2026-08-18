
import paddle
import paddle.nn as nn
import paddle.nn.functional as F


class ConvBNAct(nn.Layer):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, groups=1, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2D(
            in_ch, out_ch, kernel_size=k, stride=s, padding=p,
            groups=groups, bias_attr=False
        )
        self.bn = nn.BatchNorm2D(out_ch)
        self.act = nn.ReLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class InvertedResidual(nn.Layer):
    def __init__(self, in_ch, out_ch, stride, expand_ratio):
        super().__init__()
        hidden_ch = int(in_ch * expand_ratio)
        self.use_res = stride == 1 and in_ch == out_ch

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNAct(in_ch, hidden_ch, k=1, s=1, p=0))

        layers.extend([
            ConvBNAct(hidden_ch, hidden_ch, k=3, s=stride, groups=hidden_ch),
            ConvBNAct(hidden_ch, out_ch, k=1, s=1, p=0, act=False)
        ])

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res:
            return x + self.block(x)
        return self.block(x)


class MobileNetV2Branch(nn.Layer):
    """
    MobileNetV2-like branch.
    输入: [B, 3, 224, 224]
    输出: [B, 1280, 7, 7]
    """
    def __init__(self):
        super().__init__()

        self.stem = ConvBNAct(3, 32, k=3, s=2)

        cfgs = [
            # expand, out_ch, repeat, stride
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        layers = []
        in_ch = 32
        for expand, out_ch, repeat, stride in cfgs:
            for i in range(repeat):
                s = stride if i == 0 else 1
                layers.append(InvertedResidual(in_ch, out_ch, s, expand))
                in_ch = out_ch

        self.blocks = nn.Sequential(*layers)

        # 后续 Grad-CAM 可挂在这个层
        self.last_conv = ConvBNAct(320, 1280, k=1, s=1, p=0)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.last_conv(x)
        return x


class SEBlock(nn.Layer):
    def __init__(self, ch, reduction=4):
        super().__init__()
        hidden = max(ch // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2D(1)
        self.fc1 = nn.Conv2D(ch, hidden, kernel_size=1)
        self.fc2 = nn.Conv2D(hidden, ch, kernel_size=1)

    def forward(self, x):
        w = self.pool(x)
        w = F.relu(self.fc1(w))
        w = F.sigmoid(self.fc2(w))
        return x * w


class EfficientBlock(nn.Layer):
    """
    简化版 EfficientNet-like MBConv block.
    """
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=4):
        super().__init__()
        hidden_ch = in_ch * expand_ratio
        self.use_res = stride == 1 and in_ch == out_ch

        self.block = nn.Sequential(
            ConvBNAct(in_ch, hidden_ch, k=1, s=1, p=0),
            ConvBNAct(hidden_ch, hidden_ch, k=3, s=stride, groups=hidden_ch),
            SEBlock(hidden_ch),
            ConvBNAct(hidden_ch, out_ch, k=1, s=1, p=0, act=False)
        )

    def forward(self, x):
        if self.use_res:
            return x + self.block(x)
        return self.block(x)


class EfficientNetLikeBranch(nn.Layer):
    """
    EfficientNet-B0-like branch.
    输入: [B, 3, 224, 224]
    输出: [B, 1280, 7, 7]
    """
    def __init__(self):
        super().__init__()

        self.stem = ConvBNAct(3, 32, k=3, s=2)

        self.blocks = nn.Sequential(
            EfficientBlock(32, 16, stride=1, expand_ratio=1),
            EfficientBlock(16, 24, stride=2, expand_ratio=4),
            EfficientBlock(24, 24, stride=1, expand_ratio=4),
            EfficientBlock(24, 40, stride=2, expand_ratio=4),
            EfficientBlock(40, 40, stride=1, expand_ratio=4),
            EfficientBlock(40, 80, stride=2, expand_ratio=4),
            EfficientBlock(80, 80, stride=1, expand_ratio=4),
            EfficientBlock(80, 112, stride=1, expand_ratio=4),
            EfficientBlock(112, 192, stride=2, expand_ratio=4),
            EfficientBlock(192, 320, stride=1, expand_ratio=4),
        )

        # 后续 Grad-CAM 可挂在这个层
        self.last_conv = ConvBNAct(320, 1280, k=1, s=1, p=0)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.last_conv(x)
        return x


class PearsonGate(nn.Layer):
    """
    Pearson-like complementary gate.
    用两个分支的全局特征计算互补权重。
    """
    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(ch * 2 + 1, 256),
            nn.ReLU(),
            nn.Linear(256, 2)
        )

    def forward(self, f1, f2):
        v1 = F.adaptive_avg_pool2d(f1, 1)
        v2 = F.adaptive_avg_pool2d(f2, 1)

        v1 = paddle.flatten(v1, start_axis=1)
        v2 = paddle.flatten(v2, start_axis=1)

        v1_norm = F.normalize(v1, axis=1)
        v2_norm = F.normalize(v2, axis=1)

        corr = paddle.sum(v1_norm * v2_norm, axis=1, keepdim=True)

        x = paddle.concat([v1, v2, corr], axis=1)
        weights = F.softmax(self.fc(x), axis=1)

        w1 = weights[:, 0:1].reshape([-1, 1, 1, 1])
        w2 = weights[:, 1:2].reshape([-1, 1, 1, 1])

        f1 = f1 * (1.0 + w1)
        f2 = f2 * (1.0 + w2)

        return f1, f2, weights, corr


class ACFFM(nn.Layer):
    """
    Adaptive Complementary Feature Fusion Module.
    """
    def __init__(self, in_ch=1280, fusion_ch=512):
        super().__init__()

        self.proj1 = ConvBNAct(in_ch, fusion_ch, k=1, s=1, p=0)
        self.proj2 = ConvBNAct(in_ch, fusion_ch, k=1, s=1, p=0)

        self.gate = PearsonGate(fusion_ch)

        self.att = nn.Sequential(
            nn.AdaptiveAvgPool2D(1),
            nn.Conv2D(fusion_ch * 2, fusion_ch // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2D(fusion_ch // 4, fusion_ch * 2, kernel_size=1),
            nn.Sigmoid()
        )

        self.fuse = nn.Sequential(
            ConvBNAct(fusion_ch * 2, fusion_ch, k=1, s=1, p=0),
            ConvBNAct(fusion_ch, fusion_ch, k=3, s=1)
        )

    def forward(self, f1, f2):
        f1 = self.proj1(f1)
        f2 = self.proj2(f2)

        f1, f2, weights, corr = self.gate(f1, f2)

        x = paddle.concat([f1, f2], axis=1)
        x = x * self.att(x)
        x = self.fuse(x)

        return x, weights, corr


class CF2WRD(nn.Layer):
    """
    CF2-WRD分类模型。
    默认87类。
    """
    def __init__(self, num_classes=87, fusion_ch=512, dropout=0.3):
        super().__init__()

        self.mobile_branch = MobileNetV2Branch()
        self.efficient_branch = EfficientNetLikeBranch()

        self.acffm = ACFFM(in_ch=1280, fusion_ch=fusion_ch)

        self.pool = nn.AdaptiveAvgPool2D(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(fusion_ch, num_classes)

    def forward(self, x, return_features=False):
        mobile_feat = self.mobile_branch(x)
        efficient_feat = self.efficient_branch(x)

        fused_feat, branch_weights, pearson_corr = self.acffm(
            mobile_feat,
            efficient_feat
        )

        out = self.pool(fused_feat)
        out = paddle.flatten(out, start_axis=1)
        out = self.dropout(out)
        logits = self.classifier(out)

        if return_features:
            features = {
                "mobile_feat": mobile_feat,
                "efficient_feat": efficient_feat,
                "fused_feat": fused_feat,
                "branch_weights": branch_weights,
                "pearson_corr": pearson_corr
            }
            return logits, features

        return logits


def build_cf2_wrd(num_classes=87):
    return CF2WRD(num_classes=num_classes)
