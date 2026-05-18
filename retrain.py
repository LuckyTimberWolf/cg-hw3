"""
Standalone ESPCN retraining script.
Generates camera orbit positions automatically and trains a fresh model.
"""
import os, sys, math, json
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.renderer.Renderer import Renderer

GLB_PATH  = os.path.join(PROJECT_ROOT, "input_model", "current_model.glb")
EPOCHS    = 10
LR        = 0.001
SCALE     = 2
N_FRAMES  = 30       # orbit positions

def make_orbit_trajectory(n=30):
    """Generate n evenly-spaced camera positions orbiting the origin."""
    trajectory = []
    for i in range(n):
        yaw   = 2 * math.pi * i / n
        pitch = math.radians(20)          # slight downward angle
        radius = 5.0

        x = radius * math.cos(pitch) * math.sin(yaw)
        y = radius * math.sin(pitch)
        z = radius * math.cos(pitch) * math.cos(yaw)

        trajectory.append({
            "position": {"x": x, "y": y, "z": z},
            "rotation": {"x": -pitch, "y": yaw, "z": 0},
            "target":   {"x": 0, "y": 0, "z": 0},
            "fov":    60.0,
            "near":   0.1,
            "far":    1000.0,
            "aspect": 1.0,
            "mode":   "third_person",
        })
    return trajectory

if __name__ == "__main__":
    print("=== ESPCN Retrain ===")
    print(f"Model : {GLB_PATH}")
    print(f"Epochs: {EPOCHS}  LR: {LR}  Scale: {SCALE}x  Frames: {N_FRAMES}")

    r = Renderer()

    print("\n[1/3] Loading scene...")
    r.prepare_scene(GLB_PATH)
    print("Scene loaded.")

    print("\n[2/3] Building trajectory...")
    trajectory = make_orbit_trajectory(N_FRAMES)
    print(f"{len(trajectory)} camera positions generated.")

    print("\n[3/3] Training (this may take a few minutes)...")
    logs = r.train_dlss(trajectory, EPOCHS, LR, SCALE)
    print("\n--- Training Log ---")
    print(logs)
    print("\nDone. Weights saved to pipeline/model/espcn_weights.pth")
