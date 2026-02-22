import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, num_channels=16):
        super(ResBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(num_channels, num_channels, 3, 1, 1),
        )

    def forward(self, x):
        out = self.block(x)
        out = out + x
        return out


class RAPNet(nn.Module):
    def __init__(self, num_blocks=5, num_channels=16, input_channels=3):
        super(RAPNet, self).__init__()
        self.down_factor = 2
        in_channels = out_channels = input_channels * (self.down_factor**2)  # 3 * 4 = 12
        self.part1 = nn.Sequential(
            nn.PixelUnshuffle(2),
        )
        self.part2 = nn.Sequential(
            nn.Conv2d(in_channels, num_channels, 3, 1, 1),
            nn.LeakyReLU(inplace=True),
        )
        self.part3 = nn.ModuleList()
        for i in range(num_blocks):
            self.part3.append(ResBlock(num_channels))

        self.part4 = nn.Sequential(
            nn.Conv2d(num_channels, out_channels, 3, 1, 1),
            nn.LeakyReLU(inplace=True),
        )
        self.part5 = nn.PixelShuffle(2)

    def forward(self, y_input, u_input, v_input):
        u = F.interpolate(u_input, scale_factor=2, mode="nearest")
        v = F.interpolate(v_input, scale_factor=2, mode="nearest")
        out = torch.cat((y_input, u, v), 1)
        out = self.part1(out)
        out = self.part2(out)
        for layer in self.part3:
            out = layer(out)
        out = self.part4(out)
        out = self.part5(out)
        y, u, v = torch.chunk(out, 3, dim=1)
        u = F.interpolate(u, scale_factor=0.5, mode="bilinear", align_corners=False)
        v = F.interpolate(v, scale_factor=0.5, mode="bilinear", align_corners=False)
        y = y + y_input
        u = u + u_input
        v = v + v_input
        return (
            torch.clamp(y, min=0, max=1),
            torch.clamp(u, min=0, max=1),
            torch.clamp(v, min=0, max=1),
        )


# Only for training
class ValueNet(nn.Module):
    def __init__(self, input_channels = 3, num_channels=32):
        super().__init__()
        concat_channels = input_channels * 2
        self.encoder = nn.Sequential(
            nn.Conv2d(concat_channels, num_channels, 3, 1, 1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(num_channels, num_channels, 3, 1, 1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(num_channels, 1)

    def forward(self, state_y, state_u, state_v, actor_y, actor_u, actor_v):
        state_u = F.interpolate(state_u, scale_factor=2, mode="bilinear")
        state_v = F.interpolate(state_v, scale_factor=2, mode="bilinear")
        actor_u = F.interpolate(actor_u, scale_factor=2, mode="bilinear")
        actor_v = F.interpolate(actor_v, scale_factor=2, mode="bilinear")
        x = torch.cat([state_y, actor_y, state_u, actor_u, state_v, actor_v], dim=1)
        x = self.encoder(x).squeeze()
        return self.fc(x)


def load_rapnet(
    ckpt_path: str,
    device: str = "cuda",
    num_blocks: int = 5,
    num_channels: int = 16,
) -> RAPNet:
    model = RAPNet(num_blocks=num_blocks, num_channels=num_channels)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model

def input_constructor_val(input_res):
    batch = {
            "state_y": torch.randn(1, 1, H, W, device=device),
            "state_u": torch.randn(1, 1, H//2, W//2, device=device),
            "state_v": torch.randn(1, 1, H//2, W//2, device=device),
            "actor_y": torch.randn(1, 1, H, W, device=device),
            "actor_u": torch.randn(1, 1, H//2, W//2, device=device),
            "actor_v": torch.randn(1, 1, H//2, W//2, device=device),
    }
    return batch

def input_constructor(input_res):
    batch = {
            "y_input": torch.randn(1, 1, H, W, device=device),
            "u_input": torch.randn(1, 1, H//2, W//2, device=device),
            "v_input": torch.randn(1, 1, H//2, W//2, device=device),
    }
    return batch

if __name__ == "__main__":
    H, W = 1920, 1080
    # 模型参数量与kmac/pixel
    from ptflops import get_model_complexity_info
    device = torch.device("cpu")
    
    model = RAPNet(5, 16).to(device)
    model.eval()
    with torch.no_grad():
        macs, params = get_model_complexity_info(
            model,
            (1, H, W),
            input_constructor=input_constructor,
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
        )
    kmacs_per_pixel = macs / (H * W * 1e3)
    params_M = params / 1e6
    print(f"RAPNet Params: {params_M:.3f} M")
    print(f"RAPNet kMACs/pixel: {kmacs_per_pixel:.6f}")
    
    valmodel = ValueNet().to(device)
    valmodel.eval()
    with torch.no_grad():
        macs, params = get_model_complexity_info(
            valmodel,
            (1, H, W),
            input_constructor=input_constructor_val,
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
        )
    kmacs_per_pixel = macs / (H * W * 1e3)
    params_M = params / 1e6
    print(f"ValueNet Params: {params_M:.3f} M")
    print(f"ValueNet kMACs/pixel: {kmacs_per_pixel:.6f}")