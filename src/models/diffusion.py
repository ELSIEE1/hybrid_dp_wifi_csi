import torch
import torch.nn as nn
from .unet import UNet

class ComplexDDPM_MLP(nn.Module):
    """
    MLP 版本的噪声预测器（Hybrid-DP: no-denoiser）
    仅用于预测 ε_theta(x_t, t)
    不包含 beta、alpha、调度器等。
    """
    def __init__(self, in_channels=1, hidden_dim=64, timesteps=1000):
        super().__init__()
        self.timesteps = timesteps

        # 时间嵌入：把 t->embedding
        self.time_embed = nn.Sequential(
            nn.Embedding(timesteps, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 简单 MLP：输入 flatten(x_t) + time_embed
        self.net = nn.Sequential(
            nn.Linear(in_channels * 250 * 90 + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_channels * 250 * 90),
        )

        self.in_channels = in_channels
        self.input_dim = in_channels * 250 * 90

    def forward(self, x_t, t=None):
        if t is None:
            t = torch.zeros(x_t.size(0), dtype=torch.long, device=x_t.device)

        t_embed = self.time_embed(t)
        flat = x_t.view(x_t.size(0), -1)
        inp = torch.cat([flat, t_embed], dim=1)

        pred = self.net(inp)
        pred = pred.view(x_t.size(0), 1, 250, 90)

        return pred  # 绝不能调用 self.denoise !!!

    @torch.no_grad()
    def generate(self, batch_size, device=None):
        """
        生成与训练时同形状的 synthetic 数据：(N, 1, 250, 90)
        """
        device = device or next(self.parameters()).device

        # 这里直接采样一个 “伪 x_t” 作为输入，形状和训练时一样
        x_t = torch.randn(batch_size, self.in_channels, 250, 90, device=device)
        t = torch.zeros(batch_size, dtype=torch.long, device=device)

        # 预测噪声
        noise_pred = self.forward(x_t, t)

        # 简单构造一个“去噪”结果：x0_hat ≈ x_t - 0.1 * 噪声
        x0_hat = x_t - 0.1 * noise_pred
        return x0_hat
    def noise_sample(self, x):
        """兼容 cross-domain FID 评估用"""
        return torch.randn_like(x)
    def denoise(self, x, noise):
        """
        为跨域评估提供兼容的简单去噪函数
        MLP 不是真正 diffusion 模型，所以这里直接执行一层 mock 去噪
        """
        t = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        noise_pred = self.forward(x, t)
        return x - 0.1 * noise_pred




class ComplexDDPM_UNet(nn.Module):
    """
    Complex Diffusion model (UNet-based)
    """
    def __init__(self, in_channels=1, hidden_dim=64, timesteps=1000):
        super().__init__()
        self.net = UNet(in_channels=in_channels, out_channels=in_channels)
        self.timesteps = timesteps

    def noise_sample(self, x):
        return torch.randn_like(x)

    def denoise(self, x, noise):
        """Denoise x+noise via UNet"""
        noisy = x + noise
        t = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        return self.net(noisy, t)

    def forward(self, x):
        """✅ Standard forward compatible with Opacus"""
        noise = self.noise_sample(x)
        return self.denoise(x, noise)

    def generate(self, batch_size):
        device = next(self.parameters()).device
        z = torch.randn(batch_size, 1, 250, 90, device=device)
        t = torch.zeros(batch_size, dtype=torch.long, device=device)
        return self.net(z, t)
