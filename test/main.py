from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import torch
from depth_pro_2 import DepthPro2, load_rgb
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file


def save_depth_heatmap(depth_tensor: torch.Tensor, output_path: Path):
    """
    Converts metric depth (meters) to a Turbo colormap heatmap
    matching the Depth Pro 2 teaser (red = near, blue = far).
    """
    depth_np = depth_tensor.detach().cpu().float().numpy()

    # Convert to inverse depth (disparity) so near = high (red) and far/inf = low (blue)
    inv_depth = 1.0 / np.clip(depth_np, 1e-3, None)

    # Normalize using robust percentiles so extreme close/far outliers don't wash out colors
    valid = np.isfinite(inv_depth) & (inv_depth > 0)
    if np.any(valid):
        vmin, vmax = np.percentile(inv_depth[valid], [2, 98])
        norm_depth = np.clip((inv_depth - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
    else:
        norm_depth = np.zeros_like(inv_depth)

    # Apply the 'turbo' colormap (blue -> cyan -> green -> yellow -> red)
    cmap = matplotlib.colormaps["turbo"]
    colored_rgba = cmap(norm_depth)
    colored_rgb = (colored_rgba[:, :, :3] * 255).astype(np.uint8)

    Image.fromarray(colored_rgb).save(output_path)
    print(f"Saved depth heatmap to: {output_path}")


def main():
    # 1. Configure paths in the current directory
    base_models_dir = Path("./Models")
    model_repo = (
        "apple/DepthPro2-B"  # Options: -S (97MB), -B (386MB), -L (1.3GB), -H (3.5GB)
    )
    focal_repo = "apple/DepthPro2-focal"

    # Automatically uses the repo's folder name (e.g., ./Models/DepthPro2-B)
    model_local_dir = base_models_dir / model_repo.split("/")[-1]
    focal_local_dir = base_models_dir / focal_repo.split("/")[-1]
    base_models_dir.mkdir(parents=True, exist_ok=True)

    # 2. Download weights into ./Models
    print(f"Downloading {model_repo} to {model_local_dir}...")
    snapshot_download(repo_id=model_repo, local_dir=str(model_local_dir))

    print(f"Downloading {focal_repo} to {focal_local_dir}...")
    focal_weights_path = hf_hub_download(
        repo_id=focal_repo,
        filename="model.safetensors",
        local_dir=str(focal_local_dir),
    )

    # 3. Setup device and precision
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = torch.bfloat16 if device.type == "cuda" else torch.float32

    # 4. Load DepthPro2 and the shared focal-length estimator from ./Models
    model = DepthPro2.from_pretrained(str(model_local_dir), precision=precision)
    model.fov = FOVEstimator(precision)
    model.fov.load_state_dict(load_file(focal_weights_path))
    model = model.to(device).eval()

    transform = partial(to_normalized_tensor, device=device)

    # 5. Setup input and dynamic output paths
    input_image_path = Path("Data/img_2.jpg")
    output_dir = Path("./Output")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Creates "Output/img1_depth.png"
    output_image_path = output_dir / f"{input_image_path.stem}_depth.png"

    # 6. Run inference and save
    image, f_px = load_rgb(str(input_image_path))
    with torch.no_grad():
        prediction = model.infer(transform(image), f_px=f_px)
        depth = prediction["depth"]  # Metric depth in meters, shape (H, W)

    save_depth_heatmap(depth, output_image_path)


if __name__ == "__main__":
    main()
