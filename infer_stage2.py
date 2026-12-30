"""Minimal CLI inference script for ControlPose Stage 2 (Multi-Head MoE Sketch-to-SMPL).

Examples:
    # Single sketch -> SMPL parameters (.npz) + 3D mesh (.obj)
    python infer_stage2.py \
        --input path/to/sketch.png \
        --checkpoint path/to/best.pt \
        --smpl_dir path/to/smpl \
        --output_dir ./stage2_outputs

    # Batch inference on a folder of Stage 1 refined sketches
    python infer_stage2.py \
        --input path/to/sketches_dir \
        --checkpoint path/to/best.pt \
        --smpl_dir path/to/smpl \
        --output_dir ./stage2_outputs
"""
import argparse
import os
from typing import List

import numpy as np
import torch

from stage2.model import load_stage2_model
from stage2.preprocess import preprocess_sketch
from stage2.smpl_utils import SMPLMeshBuilder, save_obj

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
DEFAULT_MESH_COLOR = (126 / 255.0, 136 / 255.0, 175 / 255.0)


def collect_images(input_path: str) -> List[str]:
    if os.path.isfile(input_path):
        return [input_path]
    if os.path.isdir(input_path):
        files = [
            os.path.join(input_path, f)
            for f in sorted(os.listdir(input_path))
            if f.lower().endswith(IMAGE_EXTS)
        ]
        if not files:
            raise FileNotFoundError(f"No images found in directory: {input_path}")
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ControlPose Stage 2: Sketch-to-3D SMPL inference")
    parser.add_argument("--input", required=True, help="Path to a sketch image or a directory of images")
    parser.add_argument("--checkpoint", required=True, help="Path to Stage 2 checkpoint (best.pt)")
    parser.add_argument("--output_dir", default="./stage2_outputs", help="Directory to save outputs")
    parser.add_argument(
        "--smpl_dir",
        default=None,
        help="Path to SMPL model directory (containing SMPL_NEUTRAL.pkl). If omitted, only SMPL params (.npz) are saved.",
    )
    parser.add_argument(
        "--crop_mode",
        default="auto",
        choices=["auto", "resize"],
        help="Preprocessing crop mode: 'auto' (foreground bbox crop) or 'resize' (direct resize to 224x224)",
    )
    parser.add_argument("--bbox_scale", type=float, default=1.0, help="Bounding box expansion factor for auto crop")
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert image colors (255 - img) before inference (e.g., white-bg sketch -> black-bg)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device ('cuda' or 'cpu')",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading Stage 2 model from {args.checkpoint} on {device} ...")
    model = load_stage2_model(args.checkpoint, device=device)

    smpl_builder = None
    if args.smpl_dir is not None:
        print(f"Loading SMPL model from {args.smpl_dir} ...")
        smpl_builder = SMPLMeshBuilder(args.smpl_dir, device=device)

    image_paths = collect_images(args.input)
    print(f"Running Stage 2 inference on {len(image_paths)} image(s) ...")

    with torch.no_grad():
        for img_path in image_paths:
            stem = os.path.splitext(os.path.basename(img_path))[0]
            img_tensor = preprocess_sketch(
                img_path,
                crop_mode=args.crop_mode,
                bbox_scale=args.bbox_scale,
                invert=args.invert,
            ).to(device)

            pred_pose, pred_shape, pred_cam, router_logits = model(img_tensor)

            save_dict = {
                "pose_rotmat": pred_pose[0].cpu().numpy(),
                "betas": pred_shape[0].cpu().numpy(),
                "camera": pred_cam[0].cpu().numpy(),
                "router_logits": router_logits[0].cpu().numpy(),
            }

            if smpl_builder is not None:
                vertices, joints = smpl_builder(pred_pose, pred_shape)
                verts_np = vertices[0].cpu().numpy()
                save_dict["vertices"] = verts_np
                save_dict["joints"] = joints[0].cpu().numpy()

                obj_path = os.path.join(args.output_dir, f"{stem}.obj")
                save_obj(obj_path, verts_np, smpl_builder.faces, color=DEFAULT_MESH_COLOR)

            npz_path = os.path.join(args.output_dir, f"{stem}_params.npz")
            np.savez(npz_path, **save_dict)
            print(f"  [OK] {os.path.basename(img_path)} -> {npz_path}" + (f", {obj_path}" if smpl_builder else ""))

    print("Stage 2 inference complete.")


if __name__ == "__main__":
    main()
