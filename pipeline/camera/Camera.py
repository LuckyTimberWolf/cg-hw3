import numpy as np

class Camera:
    """相機視角(在scene移動)"""
    def __init__(self):
        self.position = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]
        self.target = [0.0, 0.0, 0.0]
        self.fov = 75.0
        self.near = 0.1
        self.far = 1000.0
        self.aspect = 1.0
        self.mode = "third_person"

    @staticmethod
    def from_threejs(camera_info: dict):
        """從 Three.js 傳回的 camera dict 建立 Camera 物件"""
        cam = Camera()
        
        pos = camera_info.get('position', {})
        cam.position = [pos.get('x', 0), pos.get('y', 0), pos.get('z', 0)]
        
        rot = camera_info.get('rotation', {})
        cam.rotation = [rot.get('x', 0), rot.get('y', 0), rot.get('z', 0)]
        
        target = camera_info.get('target', {})
        cam.target = [target.get('x', 0), target.get('y', 0), target.get('z', 0)]
        
        cam.fov = camera_info.get('fov', 75.0)
        cam.near = camera_info.get('near', 0.1)
        cam.far = camera_info.get('far', 1000.0)
        cam.aspect = camera_info.get('aspect', 1.0)
        cam.mode = camera_info.get('mode', 'third_person')
        
        return cam

    def get_view_matrix(self) -> np.ndarray:
        """
        Calculates the 4x4 View Matrix representing the camera's viewpoint.
        
        If the camera mode is 'third_person', it creates a look-at matrix 
        pointing toward the target (orbit control center).
        If 'first_person', it approximates the forward vector using Euler angles.
        
        Returns:
            np.ndarray: A 4x4 float32 view matrix.
        """
        eye = np.array(self.position, dtype=np.float32)  # 相機現在站在哪裡

        if self.mode == "third_person" and hasattr(self, 'target') and self.target:
            # 第三人稱視角：相機繞著一個固定點旋轉，直接看向那個點
            center = np.array(self.target, dtype=np.float32)
        else:
            # 第一人稱視角：根據頭的轉動角度（左右轉 yaw、上下仰 pitch）算出眼睛看向哪裡
            yaw, pitch = self.rotation[1], self.rotation[0]
            forward = np.array([
                -np.sin(yaw) * np.cos(pitch),  # 往左右偏移的量
                 np.sin(pitch),                 # 往上下偏移的量
                -np.cos(yaw) * np.cos(pitch)   # 往前後偏移的量
            ], dtype=np.float32)
            center = eye + forward  # 注視點 = 站的位置 + 看的方向

        up = np.array([0, 1, 0], dtype=np.float32)  # 「頭頂朝上」，Y 軸是天空方向

        # ── 算出相機的「前、右、上」三個方向 ────────────────────────────
        # 就像描述一個人站立的姿勢：他的正前方、右手邊、頭頂各指向哪裡

        # 前方向量：從相機位置指向注視點，縮成單位長度方便後續計算
        f = center - eye
        norm_f = np.linalg.norm(f)
        if norm_f < 1e-6:
            f = np.array([0, 0, -1], dtype=np.float32)  # 相機和目標點重疊時的保護
        else:
            f = f / norm_f  # 縮成長度為 1

        # 右方向量：「前方」和「天空方向」做叉積，就能算出「右手邊」
        s = np.cross(f, up)
        norm_s = np.linalg.norm(s)
        if norm_s < 1e-6:
            s = np.array([1, 0, 0], dtype=np.float32)  # 正對著天空看時的保護
        else:
            s = s / norm_s  # 縮成長度為 1

        # 重新算頭頂方向：用「右方」和「前方」叉積，比直接用天空方向更精確
        u = np.cross(s, f)

        # ── 組合成最終的 View Matrix ─────────────────────────────────────
        # 把三個方向向量排進矩陣，告訴 GPU「相機的座標系長什麼樣」
        view_matrix = np.eye(4, dtype=np.float32)
        view_matrix[0, :3] = s   # 右方
        view_matrix[1, :3] = u   # 頭頂方向
        view_matrix[2, :3] = -f  # 前方取負號（3D 圖學慣例：相機看向 -Z 方向）

        # 再加上一個「位移」：把整個場景搬到相機面前（等同於把相機移到原點）
        trans_matrix = np.eye(4, dtype=np.float32)
        trans_matrix[:3, 3] = -eye

        return view_matrix @ trans_matrix

    def get_projection_matrix(self) -> np.ndarray:
        """
        Calculates the 4x4 Perspective Projection Matrix using FOV, aspect, near, and far.

        Returns:
            np.ndarray: A 4x4 float32 perspective projection matrix.
        """
        # 視野角越大（FOV 大），這個數越小，代表看得越寬（像魚眼鏡頭）
        # 視野角越小，這個數越大，看起來像望遠鏡，遠處的東西被放大
        f = 1.0 / np.tan(np.radians(self.fov) / 2.0)
        proj = np.zeros((4, 4), dtype=np.float32)
        proj[0, 0] = f / self.aspect  # 水平方向縮放，除以長寬比讓圓形不變成橢圓
        proj[1, 1] = f                # 垂直方向縮放
        # 這兩行負責處理「深度」：把相機的 near ~ far 距離範圍壓縮到 GPU 能處理的格式
        proj[2, 2] = (self.far + self.near) / (self.near - self.far)
        proj[2, 3] = (2.0 * self.far * self.near) / (self.near - self.far)
        proj[3, 2] = -1.0  # 這行讓遠處的東西看起來比近處小（產生「近大遠小」的透視感）
        return proj

    def __repr__(self):
        return (f"Camera(pos={self.position}, rot={self.rotation}, "
                f"target={self.target}, fov={self.fov}, mode={self.mode})")
