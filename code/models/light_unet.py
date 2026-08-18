
import paddle
import paddle.nn as nn
import paddle.nn.functional as F


class DoubleConv(nn.Layer):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2D(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2D(out_ch),
            nn.ReLU(),
            nn.Conv2D(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2D(out_ch),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Layer):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2D(kernel_size=2, stride=2),
            DoubleConv(in_ch, out_ch)
        )

    def forward(self, x):
        return self.net(x)


class Up(nn.Layer):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Conv2DTranspose(
            in_ch,
            in_ch // 2,
            kernel_size=2,
            stride=2
        )
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        diff_y = x2.shape[2] - x1.shape[2]
        diff_x = x2.shape[3] - x1.shape[3]

        if diff_y != 0 or diff_x != 0:
            x1 = F.pad(
                x1,
                [diff_x // 2, diff_x - diff_x // 2,
                 diff_y // 2, diff_y - diff_y // 2]
            )

        x = paddle.concat([x2, x1], axis=1)
        return self.conv(x)


class LightUNet(nn.Layer):
    def __init__(self, num_classes=2, base_ch=32):
        super().__init__()

        self.inc = DoubleConv(3, base_ch)
        self.down1 = Down(base_ch, base_ch * 2)
        self.down2 = Down(base_ch * 2, base_ch * 4)
        self.down3 = Down(base_ch * 4, base_ch * 8)

        self.up1 = Up(base_ch * 8, base_ch * 4)
        self.up2 = Up(base_ch * 4, base_ch * 2)
        self.up3 = Up(base_ch * 2, base_ch)

        self.outc = nn.Conv2D(base_ch, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)

        logits = self.outc(x)
        return logits
