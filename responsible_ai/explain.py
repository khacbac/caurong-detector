"""Where does the model look? EigenCAM heat maps for the YOLO26 detector.

EigenCAM (Muhammad and Yeasin, 2020) needs no gradients and no class score, so it
suits a one-stage detector: it takes the feature map of a layer, finds its first
principal component over all spatial positions, and shows how strongly each
position projects onto it. Bright areas are what that layer responds to most.

For this camera the useful layer is the one that feeds the detection head at
stride 8 (``P3``, layer 16 of YOLO26s): it is the only one fine enough for 6-10 px
motorbikes. Comparing its map with the boxes shows whether a missed cluster of
motorbikes was never "seen" (dark) or seen but not separated into vehicles (bright).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

#: Index of the stride-8 neck layer (P3) that feeds YOLO26s' detection head.
P3_LAYER = 16


def eigencam(model, tile: np.ndarray, layer: int = P3_LAYER) -> np.ndarray:
    """EigenCAM map of one BGR tile, resized to the tile, scaled to [0, 1].

    Args:
        model: an Ultralytics ``YOLO`` object (PyTorch weights).
        tile: the BGR tile the detector feeds the model (480x500 for this project).
        layer: index of the layer whose activations are explained.
    """
    activations: list[torch.Tensor] = []
    net = model.model
    hook = net.model[layer].register_forward_hook(lambda _m, _i, out: activations.append(out.detach()))
    try:
        height, width = tile.shape[:2]
        size = 640
        scale = size / max(height, width)
        resized = cv2.resize(tile, (round(width * scale), round(height * scale)))
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        tensor = torch.from_numpy(canvas[:, :, ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255
        with torch.no_grad():
            net.eval()(tensor)
    finally:
        hook.remove()

    act = activations[0][0].float()  # C x H x W
    channels, h, w = act.shape
    raw = act.reshape(channels, h * w).T  # positions x channels
    flat = raw - raw.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(flat, full_matrices=False)
    projection = flat @ vh[0]
    # The sign of a principal component is arbitrary: orient it towards the positions where
    # the layer responds most strongly (largest activation norm), i.e. towards the objects.
    energy = raw.norm(dim=1)
    if torch.corrcoef(torch.stack([projection, energy]))[0, 1] < 0:
        projection = -projection
    projection = projection.reshape(h, w)
    cam = projection.clamp(min=0)
    cam = cam / cam.max() if cam.max() > 0 else cam
    cam_image = cv2.resize(cam.numpy(), (size, size), interpolation=cv2.INTER_LINEAR)
    cam_image = cam_image[: resized.shape[0], : resized.shape[1]]
    return cv2.resize(cam_image, (width, height), interpolation=cv2.INTER_LINEAR)


def overlay(tile: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend a heat map (inferno colours) over the BGR tile."""
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_INFERNO)
    return cv2.addWeighted(tile, 1 - alpha, heat, alpha, 0)
