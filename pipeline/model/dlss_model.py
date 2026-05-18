import numpy as np
import os
import gc
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def gaussian(window_size, sigma):
    gauss = torch.Tensor([np.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


class ESPCN(nn.Module):
    """
    Efficient Sub-Pixel Convolutional Neural Network (Shi et al., 2016).
    A lightweight super-resolution model suitable for real-time inference.

    Input:  (B, C_in, H, W) - low-res image, C_in = 4 (RGB + Depth)
    Output: (B, 3, H*scale, W*scale) - high-res RGB

     對原始架構的修改
    原始 ESPCN 有 3 層 Conv + ReLU。
      1. 新增第二層 Conv2d(64→64)：讓模型能學到更複雜的紋理和邊緣組合
      2. ReLU 全部換成 LeakyReLU(0.1)：避免訓練時神經元「死掉」（輸出永遠是 0 就不再學習）
    """

    def __init__(self, scale_factor: int = 2, in_channels: int = 4, num_features: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # ── 原始架構就有的層 ──────────────────────────────────────────
            # 第一層：用 5×5 的窗口掃描圖片，找出顏色和輪廓等基本特徵（64 種）
            nn.Conv2d(in_channels, num_features, 5, padding=2),
            nn.LeakyReLU(0.1, inplace=True),  # 修改：ReLU → LeakyReLU，負值給 0.1 的斜率避免神經元死掉

            # ── 新增的層 ──────────────────────────────────────────────────
            # 第二層（新增）：再用 3×3 窗口過一次，學習更複雜的特徵組合（例如紋理、材質）
            nn.Conv2d(num_features, num_features, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),

            # ── 原始架構就有的層 ──────────────────────────────────────────
            # 第三層：把 64 個特徵壓縮到 32 個，保留重要資訊、丟掉多餘的
            nn.Conv2d(num_features, 32, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),  # 修改：ReLU → LeakyReLU

            # 第四層：把 32 個特徵擴展成 PixelShuffle 需要的通道數量
            nn.Conv2d(32, 3 * scale_factor ** 2, 3, padding=1),

            # PixelShuffle：把多個通道重新排列成一張更大的圖（ESPCN 的核心）
            # 例如 scale=2：12 個通道的 256×256 → 拼成 3 個通道的 512×512
            nn.PixelShuffle(scale_factor),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the ESPCN model.
        Args: 
        x (torch.Tensor): Intput tensor of shape (B, C_in, H, W).
            Values should be normalized between [0, 1].
        Returns:
            torch.Tensor: Output upscaled RGB tensor of shape (B, 3, H*scale, W*scale).
            Values are clamped between [0, 1].
        """
        return torch.clamp(self.net(x), 0.0, 1.0)

def compute_ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """
    計算兩張圖的 SSIM（結構相似度），回傳 tensor 供反向傳播使用。

    SSIM 把圖片品質分成三個維度：
      - 亮度（luminance）：兩張圖的平均亮度是否接近
      - 對比度（contrast）：像素的明暗分布是否相似
      - 結構（structure）：紋理和邊緣的形狀是否相似

    使用 sliding window（11×11）？
    因 SSIM 是「局部」的衡量方式——它在圖片上滑動一個小視窗，
    每個位置分別算 SSIM 再平均，這樣能捕捉到局部的細節差異，
    比全圖平均更能反映人眼感知的品質。

    Args:
        pred   (Tensor): 預測的高解析度圖，shape (B, 3, H, W)，範圍 [0, 1]
        target (Tensor): 正確的高解析度圖，shape (B, 3, H, W)，範圍 [0, 1]

    Returns:
        Tensor: SSIM 值（純量），範圍 [0, 1]，越高越好
    """
    C1 = 0.01 ** 2   # 穩定常數，防止分母為 0（亮度項）
    C2 = 0.03 ** 2   # 穩定常數，防止分母為 0（對比度/結構項）

    # 建立 Gaussian 平滑窗口（模仿人眼的局部感知，中心較重要）
    # groups=pred.shape[1] 代表對每個 channel 獨立做捲積
    channel = pred.shape[1]
    window = create_window(window_size, channel).to(pred.device)

    # 用捲積計算每個局部視窗的平均值（mu）
    mu1 = F.conv2d(pred,   window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(target, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    # 計算局部方差（sigma^2）和協方差（sigma12）
    # 公式：Var(X) = E[X²] - E[X]²
    sigma1_sq = F.conv2d(pred   * pred,   window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12   = F.conv2d(pred   * target, window, padding=window_size//2, groups=channel) - mu1_mu2

    # SSIM 公式：
    # SSIM = (2*mu1*mu2 + C1)(2*sigma12 + C2) / (mu1²+mu2²+C1)(sigma1²+sigma2²+C2)
    numerator   = (2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / denominator   # 每個像素位置的 SSIM 值
    return ssim_map.mean()               # 全圖平均，變成純量


class AIUpscaler:
    """
    Wraps the ESPCN PyTorch model for integration with the rendering loop.
    Handles numpy-to-tensor conversions and device placement.
    """

    def __init__(self, scale_factor: int = 2, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.scale = scale_factor
        self.model = ESPCN(scale_factor=scale_factor, in_channels=4).to(self.device)
        self.model.eval()
        # print(f"Initialized on {self.device}, Scale: {scale_factor}x")

    def load_weights(self, path: str):
        """
        Load pretrained weights into the ESPCN model.
        Auto-detects the scale factor from the checkpoint and rebuilds the model if needed.
        """
        try:
            state_dict = torch.load(path, map_location=self.device)
            
            # Infer scale from the PixelShuffle layer weight shape
            # net.6 is the Conv2d before PixelShuffle: out_channels = 3 * scale^2
            if 'net.6.weight' in state_dict:
                out_channels = state_dict['net.6.weight'].shape[0]
                inferred_scale = int((out_channels / 3) ** 0.5)
                if inferred_scale != self.scale:
                    print(f"Scale mismatch: model={self.scale}x, weights={inferred_scale}x. Rebuilding model...")
                    self.scale = inferred_scale
                    self.model = ESPCN(scale_factor=inferred_scale, in_channels=4).to(self.device)
            
            self.model.load_state_dict(state_dict)
            self.model.eval()
            print(f"Loaded weights from {path} (scale={self.scale}x)")
        except Exception as e:
            print(f"Error loading weights: {e}")

    def train_step(self, hr_colors: np.ndarray, hr_depths: np.ndarray, epochs: int, lr: float, scale: int, batch_size: int = 4, lr_colors: np.ndarray = None, lr_depths: np.ndarray = None):
        """
        Train the ESPCN model on paired LR/HR images.
        If lr_colors/lr_depths are provided, uses natively-rendered LR inputs.
        Otherwise falls back to bicubic downsampling from HR (legacy mode).
        """

        
        if len(hr_colors) == 0:
            return "No data to train on."
            
        # Change scale if needed
        # if self.scale != scale:
        self.scale = scale
        # print(scale)
        # print(self.scale)

        self.model = ESPCN(scale_factor=scale, in_channels=4).to(self.device)
        print(f"Initialized on {self.device}, Scale: {scale}x")    
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        n, h, w = hr_colors.shape[:3]
        lr_h, lr_w = h // scale, w // scale
        
        # Convert full dataset to tensors
        hr_color_t = torch.from_numpy(hr_colors).permute(0, 3, 1, 2).to(self.device).float()  # (N, 3, H, W)
        
        # Use natively-rendered LR if provided, otherwise fall back to bicubic downsampling
        if lr_colors is not None and lr_depths is not None:
            lr_color_t = torch.from_numpy(lr_colors).permute(0, 3, 1, 2).to(self.device).float()  # (N, 3, lr_h, lr_w)
            lr_depth_t = torch.from_numpy(lr_depths).unsqueeze(1).to(self.device).float()          # (N, 1, lr_h, lr_w)
            print(f"Using natively-rendered LR inputs: {lr_color_t.shape}")
        else:
            hr_depth_t = torch.from_numpy(hr_depths).unsqueeze(1).to(self.device).float()
            lr_color_t = F.interpolate(hr_color_t, size=(lr_h, lr_w), mode='bicubic', align_corners=False).clamp(0, 1)
            lr_depth_t = F.interpolate(hr_depth_t, size=(lr_h, lr_w), mode='bilinear', align_corners=False).clamp(0, 1)
            print(f"Using bicubic-downsampled LR inputs: {lr_color_t.shape}")
        
        lr_input_t = torch.cat([lr_color_t, lr_depth_t], dim=1) # (N, 4, lr_h, lr_w)
        
        dataset_size = n
        logs = []
        

        pbar = tqdm(range(epochs), desc="Training DLSS", unit="epoch")
        
        for epoch in pbar:
            epoch_loss = 0.0
            epoch_mse = 0.0

            
            # Shuffle dataset manually
            indices = torch.randperm(dataset_size)
            
            for i in range(0, dataset_size, batch_size):
                batch_idx = indices[i:i+batch_size]
                
                b_lr_input = lr_input_t[batch_idx]
                b_hr_color = hr_color_t[batch_idx]
                
                optimizer.zero_grad()
                
                # Forward
                pred_hr = self.model(b_lr_input)
                
                if pred_hr.shape != b_hr_color.shape:
                    pred_hr = F.interpolate(pred_hr, size=(h, w), mode='bicubic', align_corners=False)
                
                # ── Loss 計算 ────────────────────────────────────────────
                # Loss 1：MSE（均方誤差）
                # 最基本的 loss，讓每個像素的預測值盡量接近正確值
                # 缺點：只看像素數值，不管圖片整體的結構和紋理
                mse_loss = F.mse_loss(pred_hr, b_hr_color)

                # Loss 2：SSIM Loss（結構相似度 loss）
                # SSIM 的值域是 [0, 1]，越接近 1 代表越像
                # 用 (1 - SSIM) 當 loss：SSIM 越高，loss 越低 → 模型往更像的方向走
                # SSIM 看的是局部的亮度、對比度和結構，比 MSE 更接近人眼感知
                ssim_loss = 1.0 - compute_ssim_loss(pred_hr, b_hr_color)

                # ── 合併兩個 Loss ────────────────────────────────────────
                # 權重 0.8 / 0.2 可以調整：
                #   MSE 主導整體亮度正確，SSIM 補充結構細節
                #   如果畫面太糊可以提高 ssim_loss 的比重
                loss = 0.8 * mse_loss + 0.2 * ssim_loss

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * len(batch_idx)
                epoch_mse += mse_loss.item() * len(batch_idx)

            
            # Average loss for the epoch
            epoch_loss /= dataset_size
            epoch_mse /= dataset_size

            
            pbar.set_postfix({'Loss': f"{epoch_loss:.4f}", 'MSE': f"{epoch_mse:.4f}"})
            
            if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == epochs - 1:
                log_msg = f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f} (MSE: {epoch_mse:.4f})"
                logs.append(log_msg)
        
        # Save weights
        save_path = os.path.join(os.path.dirname(__file__), "espcn_weights.pth")
        torch.save(self.model.state_dict(), save_path)
        logs.append(f"Weights saved to {save_path}")
        
        self.model.eval()
        
        # Free memory
        del hr_color_t, lr_color_t, lr_depth_t, lr_input_t
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        gc.collect()
        
        return "\n".join(logs)


    @torch.no_grad()
    def upscale(self, color_np: np.ndarray, depth_np: np.ndarray) -> np.ndarray:
        """
        Upscales a low-resolution frame using the ESPCN model.

        Args:
            color_np (np.ndarray): The low-res color image. Shape must be (H, W, 3). 
                                    Data type float32, range [0, 1].
            depth_np (np.ndarray): The low-res depth map. Shape must be (H, W). 
                                    Data type float32, range [0, 1] (linearized depth).

        Returns:
            np.ndarray: The upscaled high-res RGB image. 
                        Shape is (H * scale, W * scale, 3), range [0, 1], type float32.
        """
        h, w = color_np.shape[:2]

        # Step 1: 把顏色圖和深度圖合在一起，變成一張「4 層」的圖
        # 為什麼要深度？AI 看到哪裡近、哪裡遠，放大時才能把邊緣做得更清晰
        # 深度原本是一張平面（每個像素一個數字），先擴成一層才能和顏色拼在一起
        depth_np_expanded = depth_np[..., np.newaxis]
        combined = np.concatenate([color_np, depth_np_expanded], axis=-1)  # 結果：紅綠藍＋深度，共 4 層

        # Step 2: 把圖片的資料格式從「一般格式」換成「AI 看得懂的格式」
        # 一般圖片存法：(高, 寬, 層數)
        # PyTorch AI 要的格式：(層數, 高, 寬)，而且要加一個「批次」維度在最前面
        # 批次的概念：AI 通常一次處理很多張圖，就算只有一張也要包起來告訴它「這是一批」
        combined_chw = combined.transpose(2, 0, 1)
        combined_bchw = combined_chw[np.newaxis, ...]

        # Step 3: 把資料從 numpy 格式轉成 PyTorch 的 tensor 格式，才能餵給模型
        input_tensor = torch.from_numpy(combined_bchw.astype(np.float32)).to(self.device)

        # Step 4: 把圖片丟進神經網路，讓 AI 輸出放大後的高畫質版本
        # @torch.no_grad() 表示這裡只是「用」模型，不是在訓練，所以不需要記錄梯度（省記憶體）
        output_tensor = self.model(input_tensor)

        # Step 5: 把 AI 輸出的結果轉回一般圖片格式
        # 去掉批次維度、把層數移回最後面、搬回 CPU、轉成 numpy
        output_np = output_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

        return output_np
        
    def upscale_bilinear(self, color_np: np.ndarray) -> np.ndarray:
        """
        Baseline Upscale logic (Bilinear) without depth or AI processing.
        """
        import PIL.Image
        h, w = color_np.shape[:2]
        img = PIL.Image.fromarray((color_np * 255.0).clip(0, 255).astype(np.uint8))
        img = img.resize((w * self.scale, h * self.scale), PIL.Image.BILINEAR)
        return np.array(img).astype(np.float32) / 255.0

