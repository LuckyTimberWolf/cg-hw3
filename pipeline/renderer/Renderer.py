import base64
from io import BytesIO
import PIL.Image
import PIL.ImageOps
import numpy as np
import os

import moderngl
import trimesh

from pipeline.scene.Scene import Scene
from pipeline.model.diffusion_model import Diffusion_Model
from pipeline.camera.Camera import Camera
from pipeline.model.dlss_model import AIUpscaler

from pipeline.shader.shader import SCENE_VERTEX_SHADER, SCENE_FRAGMENT_SHADER

import threading
import queue

class Renderer:
    """render function and flow control"""
    def __init__(self):
        self.scene = Scene()
        self.diffusion_model = None
        self.dlss_upscaler = None
        
        self.ctx = None
        self.prog = None
        self.fbo = None
        self.vbo = None
        self.vao = None
        self.color_tex = None
        self.depth_tex = None

        self.display_res = 512
        self.scale_factor = 2
        self.render_res = self.display_res // self.scale_factor  # LR = 256x256
        self.obj_num_verts = 0
        
        # Dedicated Threading queue for OpenGL
        self.task_queue = queue.Queue()
        self.result_queue = queue.Queue()
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def _worker_loop(self):
        # ModernGL context must be created on the thread that uses it
        self.init_gl()
        
        while True:
            task = self.task_queue.get()
            if task is None:
                print("get end signal，close Worker Thread。")
                break
                
            task_type, args, kwargs = task
            print(f"Worker thread start processing: {task_type}")
            try:
                if task_type == 'prepare_scene':
                    res = self._prepare_scene(*args, **kwargs)
                elif task_type == 'render_dlss_comparison':
                    res = self._render_dlss_comparison(*args, **kwargs)
                elif task_type == 'train_dlss':
                    res = self._train_dlss(*args, **kwargs)
                elif task_type == 'render_benchmark':
                    res = self._render_benchmark(*args, **kwargs)
                elif task_type == 'render_with_controlnet':
                    res = self._render_with_controlnet(*args, **kwargs)
                else:
                    raise ValueError(f"Unknown task: {task_type}")
                print(f"Rendering {task_type} success")
                self.result_queue.put((True, res))
            except Exception as e:
                import traceback
                print(f"Rendering {task_type} error")
                traceback.print_exc()
                self.result_queue.put((False, e))
            
            self.task_queue.task_done()

    def prepare_scene(self, model_file_path: str):
        self.task_queue.put(('prepare_scene', (model_file_path,), {}))
        success, result = self.result_queue.get()
        if not success:
            raise result
        return result

    def render_dlss_comparison(self, camera_info: dict):
        print(" render_dlss_comparison to task_queue...")
        self.task_queue.put(('render_dlss_comparison', (camera_info,), {}))
        success, result = self.result_queue.get()
        if not success:
            print("render_dlss_comparison failed")
            raise result
        print("render_dlss_comparison completed")
        return result

    def render_benchmark(self, camera_info: dict):
        print(" render_benchmark to task_queue...")
        self.task_queue.put(('render_benchmark', (camera_info,), {}))
        success, result = self.result_queue.get()
        if not success:
            raise result
        return result

    def train_dlss(self, camera_info: dict, epochs: int, lr: float, scale: int):
        print(f" send train_dlss to task_queue... Epochs: {epochs}")
        self.task_queue.put(('train_dlss', (camera_info, epochs, lr, scale), {}))
        success, result = self.result_queue.get()
        if not success:
            raise result
        return result

    def init_gl(self):
        """Initializes the Headless ModernGL Context and Shaders."""
        if self.ctx is None:
            self.ctx = moderngl.create_standalone_context()
            self.prog = self.ctx.program(
                vertex_shader=SCENE_VERTEX_SHADER,
                fragment_shader=SCENE_FRAGMENT_SHADER,
            )
        
        # Recreate FBO if missing or destroyed (e.g. during resolution scaling for DLSS)
        if self.fbo is None:
            self.color_tex = self.ctx.texture((self.render_res, self.render_res), 4, dtype='f1')
            self.depth_tex = self.ctx.depth_texture((self.render_res, self.render_res))
            self.fbo = self.ctx.framebuffer(
                color_attachments=[self.color_tex],
                depth_attachment=self.depth_tex,
            )

    def _prepare_scene(self, model_file_path: str):
        """
        Loads the GLB file and generates ModernGL VBO/VAOs with Textures.
        """
        if not model_file_path:
            return None
            
        self.scene.clear()
        
        import trimesh
        # Use force='scene' to preserve multiple materials and UVs
        t_scene = trimesh.load(model_file_path, force='scene')
        
        if hasattr(self, 'render_batches'):
            for batch in self.render_batches:
                if batch['vao']: batch['vao'].release()
                if batch['vbo']: batch['vbo'].release()
                if batch['texture']: batch['texture'].release()
        self.render_batches = []
        
        # If it loaded as a simple Trimesh object instead of a Scene
        geometries = t_scene.dump() if isinstance(t_scene, trimesh.Scene) else [t_scene]
        
        for geom in geometries:
            verts = np.array(geom.vertices, dtype=np.float32)
            faces = geom.faces
            
            # Check for UVs
            has_uv = hasattr(geom.visual, 'uv') and geom.visual.uv is not None
            uvs = np.array(geom.visual.uv, dtype=np.float32) if has_uv else None
            
            if len(verts) == 0:
                continue
                
            flat_data = []
            for face in faces:
                if len(face) >= 3:
                    for i in range(1, len(face) - 1):
                        v0 = verts[face[0]]
                        v1 = verts[face[i]]
                        v2 = verts[face[i+1]]
                        
                        edge1 = v1 - v0
                        edge2 = v2 - v0
                        normal = np.cross(edge1, edge2)
                        norm_mag = np.linalg.norm(normal)
                        if norm_mag > 0:
                            normal = normal / norm_mag
                        else:
                            normal = np.array([0, 1, 0], dtype=np.float32)
                            
                        uv0 = uvs[face[0]] if has_uv else np.array([0, 0], dtype=np.float32)
                        uv1 = uvs[face[i]] if has_uv else np.array([0, 0], dtype=np.float32)
                        uv2 = uvs[face[i+1]] if has_uv else np.array([0, 0], dtype=np.float32)
                        
                        flat_data.extend([*v0, *normal, *uv0])
                        flat_data.extend([*v1, *normal, *uv1])
                        flat_data.extend([*v2, *normal, *uv2])
                        
            vertex_data = np.array(flat_data, dtype=np.float32)
            obj_num_verts = len(vertex_data) // 8
            
            if obj_num_verts == 0:
                continue
                
            vbo = self.ctx.buffer(vertex_data.tobytes())
            vao = self.ctx.vertex_array(
                self.prog, [(vbo, '3f 3f 2f', 'in_position', 'in_normal', 'in_uv')]
            )
            
            # Texture extraction
            gl_texture = None
            if hasattr(geom.visual, 'material'):
                mat = geom.visual.material
                img = None
                if hasattr(mat, 'baseColorTexture') and mat.baseColorTexture is not None:
                    img = mat.baseColorTexture
                elif hasattr(mat, 'image') and mat.image is not None:
                    img = mat.image
                    
                if img is not None:
                    # Convert to RGB, flip Y for OpenGL
                    img = img.convert('RGB').transpose(PIL.Image.FLIP_TOP_BOTTOM)
                    gl_texture = self.ctx.texture(img.size, 3, img.tobytes())
                    gl_texture.build_mipmaps()
                    # Ensure repeating and linear filtering for GLB compatibility
                    gl_texture.repeat_x = True
                    gl_texture.repeat_y = True
                    # Set filter correctly for mipmaps
                    gl_texture.filter = (self.ctx.LINEAR_MIPMAP_LINEAR, self.ctx.LINEAR)
                    
            self.render_batches.append({
                'vao': vao,
                'vbo': vbo,
                'texture': gl_texture,
                'num_verts': obj_num_verts
            })
            
        self.vao = True # Dummy flag so we don't think it's empty
        return len(geometries)

    def _linearize_depth(self, depth_raw: np.ndarray, near: float, far: float) -> np.ndarray:
        """
        Convert non-linear OpenGL depth to linear [0, 1].

        Args:
            depth_raw (np.ndarray): OpenGL perspective depth array [0,1].
            near (float): Camera near clipping plane.
            far (float): Camera far clipping plane.

        Returns:
            np.ndarray: Linearized depth array.
        """
        z_ndc = depth_raw * 2.0 - 1.0
        z_linear = (2.0 * near * far) / (far + near - z_ndc * (far - near))
        return z_linear / far

    def _render_scene_to_fbo(self, camera: Camera):
        """
        Renders the VBO to the low-res FBO and reads back the numpy arrays.

        Args:
            camera (Camera): The python Camera object with projection logic.

        Returns:
            tuple[np.ndarray, np.ndarray]: (color float32 image [H,W,3], linear depth [H,W]).
        """
        self.init_gl()
        if not self.vao:
             # Nothing loaded
             return np.zeros((self.render_res, self.render_res, 3), dtype=np.float32), \
                    np.zeros((self.render_res, self.render_res), dtype=np.float32)

        self.fbo.use()
        self.ctx.viewport = (0, 0, self.render_res, self.render_res)
        self.ctx.clear(0.1, 0.1, 0.15, 1.0) # Dark gray background
        self.ctx.enable(moderngl.DEPTH_TEST)

        # Set uniforms
        view = camera.get_view_matrix()
        proj = camera.get_projection_matrix()
        model_mat = np.eye(4, dtype=np.float32)

        self.prog['u_view'].write(view.T.astype('f4').tobytes())
        self.prog['u_proj'].write(proj.T.astype('f4').tobytes())
        self.prog['u_model'].write(model_mat.T.astype('f4').tobytes())
        self.prog['u_cam_pos'].value = tuple(camera.position)
        self.prog['u_color'].value = (0.7, 0.7, 0.8)
        # 光源放在相機右上方，讓場景有立體感（位置參考 Three.js 的 dirLight）
        self.prog['u_light_pos'].value = (10.0, 20.0, 10.0)

        # Draw
        if hasattr(self, 'render_batches'):
            for batch in self.render_batches:
                if batch['texture']:
                    batch['texture'].use(location=0)
                    if 'u_texture' in self.prog:
                        self.prog['u_texture'].value = 0
                    if 'u_use_texture' in self.prog:
                        self.prog['u_use_texture'].value = True
                else:
                    if 'u_use_texture' in self.prog:
                        self.prog['u_use_texture'].value = False
                batch['vao'].render(moderngl.TRIANGLES, vertices=batch['num_verts'])

        # Read back Color
        raw_color = self.color_tex.read()
        color = np.frombuffer(raw_color, dtype=np.uint8).reshape(self.render_res, self.render_res, 4)
        color = color[::-1, :, :3].copy().astype(np.float32) / 255.0  # Strip Alpha and flip Y

        # Read back Depth
        raw_depth = self.depth_tex.read()
        depth = np.frombuffer(raw_depth, dtype=np.float32).reshape(self.render_res, self.render_res)
        depth = depth[::-1].copy()  # flip Y

        # Linearize Depth
        linear_depth = self._linearize_depth(depth, camera.near, camera.far)

        return color, linear_depth


    def render_with_controlnet(self, b64_depth: str, prompt: str, camera_info: dict):
        """Queue render_with_controlnet onto the GL worker thread and wait for result."""
        self.task_queue.put(('render_with_controlnet', (b64_depth, prompt, camera_info), {}))
        success, result = self.result_queue.get()
        if not success:
            raise result
        return result

    def _render_with_controlnet(self, b64_depth: str, prompt: str, camera_info: dict):
        """
        Executes ControlNet pipeline

        """
        # ==========================================
        # 1. Parse Camera
        # ==========================================
        camera = None
        if camera_info:
            camera = Camera.from_threejs(camera_info)
            self.scene.set_camera(camera)
            print(f"Camera loaded: {camera}")
            
        if not camera:
             raise ValueError("Camera data is missing.")

        # ==========================================
        # 2. DLSS Upscale Pipeline (Software 3D->2D)
        # ==========================================

        
        # Render internal low-res OpenGL representation
        low_res_color, low_res_depth = self._render_scene_to_fbo(camera)

        # ── 把低畫質的畫面放大 ──────────────────────────────────────────
        if self.dlss_upscaler is None:
            self.dlss_upscaler = AIUpscaler(scale_factor=self.scale_factor)
        weights_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'espcn_weights.pth')
        if os.path.exists(weights_path):
            # 使用者之前有訓練過 AI 模型：用神經網路放大，AI 會參考深度資訊讓邊緣更清晰
            self.dlss_upscaler.load_weights(weights_path)
            high_res_color = self.dlss_upscaler.upscale(low_res_color, low_res_depth)
        else:
            # 還沒有訓練好的模型：改用傳統的插值放大（畫面會比較模糊，但至少能用）
            high_res_color = self.dlss_upscaler.upscale_bilinear(low_res_color)

        # 顏色數值從小數（0.0～1.0）轉成整數（0～255），才能存成一般圖片格式
        dlss_image_uint8 = (np.clip(high_res_color, 0.0, 1.0) * 255).astype(np.uint8)
        dlss_pil = PIL.Image.fromarray(dlss_image_uint8)

        # ==========================================
        # 3. Upscale image input for ControlNet
        # ==========================================
        if not b64_depth or not b64_depth.startswith('data:image'):
            raise ValueError("Invalid Base64 depth map from Frontend. Did object render completely?")

        if not prompt:
            raise ValueError("Please provide a prompt for ControlNet!")

        # 前端傳來的深度圖是用文字編碼過的圖片（Base64），先把它解碼回真正的圖片
        header, encoded = b64_depth.split(",", 1)
        data = base64.b64decode(encoded)

        # 把解碼後的原始資料變成可以操作的圖片物件，並統一成 RGB 三個顏色通道
        depth_pil = PIL.Image.open(BytesIO(data)).convert("RGB")

        # 把深度圖的明暗翻轉：
        # 前端送來的圖「白色 = 遠、黑色 = 近」
        # 但 ControlNet AI 模型期望的是「白色 = 近、黑色 = 遠」
        # 所以要先翻轉，否則 AI 會搞混前景和背景
        depth_pil = PIL.ImageOps.invert(depth_pil)

        # ControlNet 只接受 512×512 大小的圖片作為輸入，調整尺寸
        depth_pil_512 = depth_pil.resize((512, 512), PIL.Image.LANCZOS)

        # ==========================================
        # 4. Run ControlNet
        # ==========================================
        if self.diffusion_model is None:
            # 第一次使用才載入 AI 模型（模型很大，不需要用的時候先不佔記憶體）
            self.diffusion_model = Diffusion_Model()
        # 把深度圖和使用者輸入的文字描述交給 AI，生成一張風格化的圖片
        controlnet_pil = self.diffusion_model.generate(depth_pil_512, prompt)

        return dlss_pil, controlnet_pil
    def _render_dlss_comparison(self, camera_info: dict):
        """
        Produce a comparison between DLSS OFF (Bilinear) and DLSS ON (AI Upscale).
        Does NOT rely on Base64 depth from Three.js or run ControlNet.

        Args:
            camera_info (dict): The camera params from frontend

        Returns:
            Tuple[PIL.Image.Image, PIL.Image.Image, str]: (dlss_off_pil, dlss_on_pil, status_message)
        """
        # ── Step 1：解析相機參數 ──────────────────────────────────────────
        # 把前端 Three.js 傳來的 JSON（位置、旋轉、FOV...）轉成 Python Camera 物件
        cam = Camera.from_threejs(camera_info)
        self.scene.set_camera(cam)

        # ── Step 2：用 OpenGL 算繪一張低解析度的畫面 ─────────────────────
        # 這就是 DLSS 的「輸入」——故意用低解析度算，速度快但畫質差
        # 回傳 color_lr (H, W, 3) 和 depth_lr (H, W)，都是 float32，範圍 [0,1]
        color_lr, depth_lr = self._render_scene_to_fbo(cam)

        # ── Step 3：建立（或取得）AI 放大器，並嘗試載入訓練好的權重 ────────
        # 如果還沒建立 dlss_upscaler，先建一個
        if self.dlss_upscaler is None:
            self.dlss_upscaler = AIUpscaler(scale_factor=self.scale_factor)

        # 找看看有沒有已訓練好的模型權重檔（espcn_weights.pth）
        weights_path = os.path.join(
            os.path.dirname(__file__), '..', 'model', 'espcn_weights.pth'
        )
        has_weights = os.path.exists(weights_path)

        if has_weights:
            # 有權重就載入，load_weights() 會自動偵測 scale 並重建模型
            self.dlss_upscaler.load_weights(weights_path)

        # 取得實際使用的放大倍率（可能被 load_weights 更新了）
        actual_scale = self.dlss_upscaler.scale

        # ── Step 4：DLSS OFF — 傳統 Bilinear 放大（當作對照組）───────────
        # Bilinear 就是普通插值放大，速度快但會糊
        # 這是沒有 AI 的情況下，把低解析度圖片放大到同樣尺寸
        high_res_bilinear = self.dlss_upscaler.upscale_bilinear(color_lr)

        # 把 float32 (範圍 0~1) 轉成 uint8 (範圍 0~255)，PIL 才能顯示
        dlss_off_pil = PIL.Image.fromarray(
            (high_res_bilinear * 255).clip(0, 255).astype(np.uint8)
        )

        # ── Step 5：如果沒有權重，只能回傳 Bilinear 結果 ─────────────────
        # 告訴前端「還沒訓練，先看 Bilinear 的效果」
        if not has_weights:
            return dlss_off_pil, None, "state：no pth file, show Bilinear upscaled result"

        # ── Step 6：DLSS ON — AI 放大（主角）────────────────────────────
        # 把低解析度的顏色圖 + 深度圖一起丟進 ESPCN 神經網路
        # 深度幫助模型判斷邊緣，讓放大結果更銳利
        high_res_ai = self.dlss_upscaler.upscale(color_lr, depth_lr)

        # 同樣轉成 PIL 圖片
        dlss_on_pil = PIL.Image.fromarray(
            (high_res_ai * 255).clip(0, 255).astype(np.uint8)
        )

        return dlss_off_pil, dlss_on_pil, f"Render Completed (ESPCN {actual_scale}x Upscaled from .pth)"

    def _train_dlss(self, camera_trajectory: list, epochs: int, lr: float, scale: int):

        hr_colors = []
        hr_depths = []
        lr_colors = []
        lr_depths = []
        
        original_res = self.render_res
        lr_res = original_res  # e.g. 256
        hr_res = lr_res * scale  # e.g. 256 * 2 = 512
        
        def _release_fbo():
            if self.fbo:
                self.fbo.release()
                self.color_tex.release()
                self.depth_tex.release()
                self.fbo = None
                self.color_tex = None
                self.depth_tex = None
            
        try:
            for camera_info in camera_trajectory:
                cam = Camera.from_threejs(camera_info)
                
                # Render LR natively
                self.render_res = lr_res
                _release_fbo()
                lr_color, lr_depth = self._render_scene_to_fbo(cam)
                lr_colors.append(lr_color)
                lr_depths.append(lr_depth)
                
                # Render HR natively
                self.render_res = hr_res
                _release_fbo()
                hr_color, hr_depth = self._render_scene_to_fbo(cam)
                hr_colors.append(hr_color)
                hr_depths.append(hr_depth)
        finally:
            # Restore original res
            self.render_res = original_res
            _release_fbo()
                
        if not hr_colors:
            return "Error: No frames recorded in trajectory."
            
        # Stack into batches: (N, H, W, C)
        hr_colors_batch = np.stack(hr_colors, axis=0)
        hr_depths_batch = np.stack(hr_depths, axis=0)
        lr_colors_batch = np.stack(lr_colors, axis=0)
        lr_depths_batch = np.stack(lr_depths, axis=0)
                
        if self.dlss_upscaler is None:
             self.dlss_upscaler = AIUpscaler(scale_factor=self.scale_factor)
             
        log_output = self.dlss_upscaler.train_step(
            hr_colors_batch, hr_depths_batch,
            epochs, lr, scale,
            lr_colors=lr_colors_batch, lr_depths=lr_depths_batch,
        )
        return log_output

    def _render_benchmark(self, camera_info: dict):
        """
        Render a benchmark comparison grid: Low-Res, Bilinear, ESPCN, Ground Truth.
        Computes PSNR/SSIM for each method vs HR ground truth.

        Returns:
            (grid_pil, score_string): 對比格子圖片 + PSNR/SSIM 分數文字
        """
        print("[Benchmark] Starting benchmark...")
        cam = Camera.from_threejs(camera_info)
        print(f"[Benchmark] Camera parsed: {cam}")

        # ── Step 1：渲染低解析度畫面（256×256）─────────────────────────
        # 這是 AI 的「輸入」，刻意用低解析度模擬效能受限的情況
        color_lr, depth_lr = self._render_scene_to_fbo(cam)
        print(f"[Benchmark] LR rendered: {color_lr.shape}")

        # ── Step 2：渲染高解析度畫面當作「正確答案」（Ground Truth）──────
        # 做法：暫時把 FBO 解析度切換成 HR，渲染完再切回來
        lr_res = self.render_res
        hr_res = lr_res * self.scale_factor

        # 釋放舊的 FBO，準備建一個新的高解析度 FBO
        if self.fbo:
            self.fbo.release()
            self.color_tex.release()
            self.depth_tex.release()
            self.fbo = None
            self.color_tex = None
            self.depth_tex = None

        self.render_res = hr_res
        color_hr, depth_hr = self._render_scene_to_fbo(cam)
        print(f"[Benchmark] HR ground truth rendered: {color_hr.shape}")

        # 渲染完，切回低解析度
        if self.fbo:
            self.fbo.release()
            self.color_tex.release()
            self.depth_tex.release()
            self.fbo = None
            self.color_tex = None
            self.depth_tex = None
        self.render_res = lr_res

        # ── Step 3：建立放大器，並嘗試載入訓練好的權重 ───────────────────
        if self.dlss_upscaler is None:
            self.dlss_upscaler = AIUpscaler(scale_factor=self.scale_factor)

        weights_path = os.path.join(
            os.path.dirname(__file__), '..', 'model', 'espcn_weights.pth'
        )
        has_weights = os.path.exists(weights_path)
        if has_weights:
            self.dlss_upscaler.load_weights(weights_path)

        # ── Step 4：用兩種方法放大低解析度畫面 ──────────────────────────
        # 方法 A：Bilinear（傳統插值）
        color_bilinear = self.dlss_upscaler.upscale_bilinear(color_lr)

        # 方法 B：ESPCN AI 放大（需要有訓練好的權重）
        color_espcn = None
        if has_weights:
            color_espcn = self.dlss_upscaler.upscale(color_lr, depth_lr)

        # ── Step 5：計算 PSNR 和 SSIM 分數 ──────────────────────────────
        gt = color_hr  # Ground Truth，shape: (hr_res, hr_res, 3)

        def compute_psnr(pred, target):
            """
            PSNR（峰值信噪比）：值越高代表兩張圖越像
            公式：10 * log10(1 / MSE)，MSE 是兩張圖的均方誤差
            一般 >30dB 算不錯，>40dB 幾乎看不出差別
            """
            mse = np.mean((pred - target) ** 2)
            if mse == 0:
                return float('inf')
            return 10 * np.log10(1.0 / mse)

        def compute_ssim(pred, target):
            """
            SSIM（結構相似度）：值越接近 1 代表兩張圖結構越像
            比 PSNR 更符合人眼感知——人眼看結構和對比，不只看像素差值
            """
            pred_gray   = np.mean(pred,   axis=2)
            target_gray = np.mean(target, axis=2)
            C1, C2 = (0.01 ** 2), (0.03 ** 2)
            mu1 = np.mean(pred_gray)
            mu2 = np.mean(target_gray)
            sigma1_sq = np.var(pred_gray)
            sigma2_sq = np.var(target_gray)
            sigma12   = np.mean((pred_gray - mu1) * (target_gray - mu2))
            numerator   = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
            denominator = (mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2)
            return numerator / denominator

        psnr_bilinear = compute_psnr(color_bilinear, gt)
        ssim_bilinear = compute_ssim(color_bilinear, gt)

        status_lines = [
            f"Bilinear  — PSNR: {psnr_bilinear:.2f} dB | SSIM: {ssim_bilinear:.4f}",
        ]

        if color_espcn is not None:
            psnr_espcn = compute_psnr(color_espcn, gt)
            ssim_espcn = compute_ssim(color_espcn, gt)
            status_lines.append(
                f"ESPCN AI  — PSNR: {psnr_espcn:.2f} dB | SSIM: {ssim_espcn:.4f}"
            )
        else:
            status_lines.append("ESPCN AI  — 尚未訓練（無 .pth 檔）")

        print("[Benchmark] Scores computed.")

        # ── Step 6：把四張圖排成 2×2 的對比格子 ─────────────────────────
        # 格子佈局：
        #   左上：低解析度（Nearest 放大，保留像素感）  右上：Ground Truth
        #   左下：Bilinear 放大                        右下：ESPCN AI 放大
        def to_pil(arr):
            return PIL.Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8))

        lr_pil_upscaled = to_pil(color_lr).resize((hr_res, hr_res), PIL.Image.NEAREST)
        gt_pil          = to_pil(gt)
        bilinear_pil    = to_pil(color_bilinear)
        espcn_pil       = to_pil(color_espcn) if color_espcn is not None \
                          else PIL.Image.new('RGB', (hr_res, hr_res), (50, 50, 50))

        grid_pil = PIL.Image.new('RGB', (hr_res * 2, hr_res * 2), (30, 30, 30))
        grid_pil.paste(lr_pil_upscaled, (0,      0))
        grid_pil.paste(gt_pil,          (hr_res,  0))
        grid_pil.paste(bilinear_pil,    (0,      hr_res))
        grid_pil.paste(espcn_pil,       (hr_res, hr_res))

        print("[Benchmark] Generating comparison grid...")
        print(f"[Benchmark] Grid generated: {grid_pil.size}")

        return grid_pil, "\n".join(status_lines)