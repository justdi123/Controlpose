"""Minimal SMPL mesh reconstruction and OBJ export utilities for Stage 2."""
import inspect
import os
from typing import Optional, Tuple, Union

import numpy as np
import torch

# Compatibility shims for smplx / chumpy on Python 3.11+ and NumPy >= 1.24.
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

for _attr, _val in {
    "bool": np.bool_,
    "int": np.int_,
    "float": np.float64,
    "complex": np.complex128,
    "object": np.object_,
    "str": np.str_,
    "unicode": np.str_,
}.items():
    if not hasattr(np, _attr):
        setattr(np, _attr, _val)


class SMPLMeshBuilder:
    """Reconstruct SMPL vertices (B, 6890, 3) directly from predicted rotation matrices and betas."""

    def __init__(self, smpl_model_dir: str, device: Union[str, torch.device] = "cuda"):
        try:
            import smplx
        except ImportError as exc:
            raise ImportError(
                "smplx is required for SMPL mesh reconstruction. Install it with `pip install smplx`."
            ) from exc

        if not os.path.exists(smpl_model_dir):
            raise FileNotFoundError(f"SMPL model path not found: {smpl_model_dir}")

        self.smpl = smplx.SMPL(model_path=smpl_model_dir, create_transl=False).to(device)
        self.smpl.eval()
        self.faces = np.asarray(self.smpl.faces, dtype=np.int32)

    @torch.no_grad()
    def __call__(self, pred_pose: torch.Tensor, pred_shape: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run SMPL forward pass.

        Args:
            pred_pose: Rotation matrices of shape (B, 24, 3, 3).
            pred_shape: Shape coefficients (betas) of shape (B, 10).

        Returns:
            Tuple of (vertices [B, 6890, 3], joints [B, J, 3]).
        """
        out = self.smpl(
            global_orient=pred_pose[:, :1],
            body_pose=pred_pose[:, 1:],
            betas=pred_shape,
            pose2rot=False,
        )
        return out.vertices, out.joints


def save_obj(
    obj_path: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    color: Optional[Tuple[float, float, float]] = None,
) -> None:
    """Write a triangle mesh to Wavefront .obj (and optional .mtl if color is provided)."""
    os.makedirs(os.path.dirname(os.path.abspath(obj_path)), exist_ok=True)

    mtl_name = None
    if color is not None:
        mtl_path = os.path.splitext(obj_path)[0] + ".mtl"
        mtl_name = os.path.basename(mtl_path)
        with open(mtl_path, "w", encoding="utf-8") as mf:
            mf.write("newmtl material0\n")
            mf.write("Ka 0.2 0.2 0.2\n")
            mf.write(f"Kd {color[0]:.4f} {color[1]:.4f} {color[2]:.4f}\n")
            mf.write("Ks 0.5 0.5 0.5\n")
            mf.write("Ns 32\n")
            mf.write("d 1.0\n")
            mf.write("illum 2\n")

    with open(obj_path, "w", encoding="utf-8") as f:
        f.write("# ControlPose Stage 2 SMPL Mesh\n")
        if mtl_name is not None:
            f.write(f"mtllib {mtl_name}\n\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        if mtl_name is not None:
            f.write("\nusemtl material0\n")
        for face in faces:
            f.write(f"f {int(face[0]) + 1} {int(face[1]) + 1} {int(face[2]) + 1}\n")
