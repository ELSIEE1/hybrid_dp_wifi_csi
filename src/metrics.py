# metrics.py
import numpy as np
from skimage.metrics import structural_similarity as ssim

def compute_ssim(real_np, synth_np):
    """Compute mean SSIM over a batch. Inputs are numpy arrays shaped [N, H, W, C]."""
    scores = []
    for img1, img2 in zip(real_np, synth_np):
        # 自动调整通道位置
        if img1.ndim == 3 and img1.shape[0] in (1, 3):  # NCHW 转 NHWC
            img1 = np.transpose(img1, (1, 2, 0))
            img2 = np.transpose(img2, (1, 2, 0))
        s = ssim(img1, img2, data_range=1.0, channel_axis=-1)
        scores.append(s)
    return float(np.mean(scores))
