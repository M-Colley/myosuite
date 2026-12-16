# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Backend-agnostic binocular active-vision and eccentric-acuity observation terms.

Works identically on single-env NumPy arrays (CPU ``MyoGymnasiumEnv``) and batched
PyTorch GPU tensors (``mjlab`` / ``Madrona-MJWarp`` camera batches) without
importing ``torch`` or ``mjlab`` at module import time.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from myosuite.terms._array import xp_asarray

if TYPE_CHECKING:
    from myosuite.core.protocols import EnvAccessor


def _is_torch_tensor(arr: Any) -> bool:
    return type(arr).__module__.startswith("torch")


def eccentricity_acuity_weights(
    height: int,
    width: int,
    *,
    fovy_deg: float = 75.0,
    gaze_uv: tuple[float, float] | Any = (0.0, 0.0),
    half_resolution_deg: float = 2.3,
    xp: Any = np,
    device: Any | None = None,
) -> Any:
    """Compute Strimling-Geisler cortical-magnification acuity weights in ``(0, 1]``.

    Args:
        height: Frame height in pixels (> 0).
        width: Frame width in pixels (> 0).
        fovy_deg: Vertical field of view in degrees ``(0, 180)``.
        gaze_uv: Normalized fixation center ``(u, v)`` in ``[-1, 1]^2``, shape
            ``(2,)`` or ``(N, 2)`` for batched fixation offsets.
        half_resolution_deg: Eccentricity ``e_2`` [deg] where spatial acuity drops
            to 50 % of foveal peak (default ``2.3`` deg).
        xp: Array module (``numpy`` or ``torch``).
        device: Optional torch device.

    Returns:
        Acuity weight map of shape ``(height, width)`` or ``(N, height, width)``
        with ``float32`` dtype.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    if not (0.0 < fovy_deg < 180.0):
        raise ValueError(f"fovy_deg must lie in (0, 180), got {fovy_deg}")
    if half_resolution_deg <= 0.0:
        raise ValueError(
            f"half_resolution_deg must be positive, got {half_resolution_deg}"
        )

    tan_half_y = math.tan(0.5 * math.radians(fovy_deg))
    tan_half_x = tan_half_y * (float(width) / float(height))

    is_torch = getattr(xp, "__name__", "") == "torch"
    if is_torch:
        ys = xp.linspace(-1.0, 1.0, height, dtype=xp.float32, device=device)
        xs = xp.linspace(-1.0, 1.0, width, dtype=xp.float32, device=device)
        yy, xx = xp.meshgrid(ys, xs, indexing="ij")
        uv = xp.as_tensor(gaze_uv, dtype=xp.float32, device=device)
        if uv.ndim == 1:
            dx = (xx - uv[0]) * tan_half_x
            dy = (yy - uv[1]) * tan_half_y
        else:
            dx = (xx.unsqueeze(0) - uv[:, 0:1].unsqueeze(-1)) * tan_half_x
            dy = (yy.unsqueeze(0) - uv[:, 1:2].unsqueeze(-1)) * tan_half_y
        ecc_rad = xp.atan(xp.sqrt(dx * dx + dy * dy))
        ecc_deg = ecc_rad * (180.0 / math.pi)
        return float(half_resolution_deg) / (ecc_deg + float(half_resolution_deg))

    ys_np = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    xs_np = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    yy_np, xx_np = np.meshgrid(ys_np, xs_np, indexing="ij")
    uv_np = np.asarray(gaze_uv, dtype=np.float32)
    if uv_np.ndim == 1:
        dx_np = (xx_np - uv_np[0]) * tan_half_x
        dy_np = (yy_np - uv_np[1]) * tan_half_y
    else:
        dx_np = (xx_np[None, :, :] - uv_np[:, 0:1, None]) * tan_half_x
        dy_np = (yy_np[None, :, :] - uv_np[:, 1:2, None]) * tan_half_y
    ecc_deg_np = np.degrees(np.arctan(np.sqrt(dx_np * dx_np + dy_np * dy_np)))
    return (
        np.float32(half_resolution_deg) / (ecc_deg_np + np.float32(half_resolution_deg))
    ).astype(np.float32)


def _numpy_box_pyramid_level(batch_nhwc: np.ndarray, stride: int) -> np.ndarray:
    """Downsample and nearest-upsample ``(N, H, W, C)`` float32 frames by ``stride``."""
    if stride <= 1:
        return batch_nhwc
    n, h, w, c = batch_nhwc.shape
    sh = max(1, h // stride)
    sw = max(1, w // stride)
    ph = sh * stride
    pw = sw * stride
    cropped = batch_nhwc[:, :ph, :pw, :]
    pooled = cropped.reshape(n, sh, stride, sw, stride, c).mean(axis=(2, 4))
    y_idx = np.minimum((np.arange(h) * sh) // h, sh - 1)
    x_idx = np.minimum((np.arange(w) * sw) // w, sw - 1)
    return pooled[:, y_idx[:, None], x_idx[None, :], :].astype(np.float32, copy=False)


def foveated_acuity_transform(
    images: Any,
    *,
    fovy_deg: float = 75.0,
    gaze_uv: tuple[float, float] | Any = (0.0, 0.0),
    half_resolution_deg: float = 2.3,
    n_levels: int = 4,
) -> Any:
    """Apply vectorized eccentric-acuity mip-pyramid foveation to CPU or GPU frames.

    Supports single ``(H, W, C)`` or batched ``(N, H, W, C)`` images on both NumPy
    and PyTorch (including CUDA batches from ``mjlab`` / ``Madrona-MJWarp``) with
    zero Python loops over the batch dimension.

    Args:
        images: Image array or tensor of shape ``(H, W, C)`` or ``(N, H, W, C)``.
        fovy_deg: Vertical field of view [deg].
        gaze_uv: Fixation point ``(u, v)`` in ``[-1, 1]^2`` (shape ``(2,)`` or ``(N, 2)``).
        half_resolution_deg: Half-acuity eccentricity ``e_2`` [deg].
        n_levels: Number of dyadic mip levels (>= 2).

    Returns:
        Foveated float32 image array/tensor matching the leading dimensions of *images*.
    """
    if n_levels < 2:
        raise ValueError(f"n_levels must be >= 2, got {n_levels}")

    if _is_torch_tensor(images):
        import torch
        import torch.nn.functional as F

        unbatched = images.ndim == 3
        x = images.unsqueeze(0) if unbatched else images
        if x.ndim != 4:
            raise ValueError(
                f"Expected 3D or 4D image tensor, got shape {tuple(images.shape)}"
            )
        x_f = x.to(dtype=torch.float32)
        n, h, w, c = x_f.shape
        nchw = x_f.permute(0, 3, 1, 2)

        levels = [nchw]
        cur = nchw
        for _ in range(1, n_levels):
            if cur.shape[2] > 1 and cur.shape[3] > 1:
                cur = F.avg_pool2d(cur, kernel_size=2, stride=2, ceil_mode=True)
            up = F.interpolate(cur, size=(h, w), mode="bilinear", align_corners=False)
            levels.append(up)
        stack = torch.stack(levels, dim=0)  # (L, N, C, H, W)

        acuity = eccentricity_acuity_weights(
            h,
            w,
            fovy_deg=fovy_deg,
            gaze_uv=gaze_uv,
            half_resolution_deg=half_resolution_deg,
            xp=torch,
            device=x_f.device,
        )
        if acuity.ndim == 2:
            acuity = acuity.unsqueeze(0).expand(n, h, w)
        lod = torch.log2(1.0 / acuity.clamp_min(1e-6)).clamp(0.0, float(n_levels - 1))
        idx_lo = lod.floor().to(dtype=torch.long).clamp(0, n_levels - 1)
        idx_hi = (idx_lo + 1).clamp(0, n_levels - 1)
        alpha = (lod - idx_lo.to(dtype=torch.float32)).unsqueeze(1)  # (N, 1, H, W)

        gather_lo = idx_lo.unsqueeze(0).unsqueeze(2).expand(1, n, c, h, w)
        gather_hi = idx_hi.unsqueeze(0).unsqueeze(2).expand(1, n, c, h, w)
        val_lo = torch.gather(stack, dim=0, index=gather_lo).squeeze(0)
        val_hi = torch.gather(stack, dim=0, index=gather_hi).squeeze(0)
        out = ((1.0 - alpha) * val_lo + alpha * val_hi).permute(0, 2, 3, 1)
        return out.squeeze(0) if unbatched else out

    arr = np.asarray(images, dtype=np.float32)
    unbatched_np = arr.ndim == 3
    batch = arr[None, ...] if unbatched_np else arr
    if batch.ndim != 4:
        raise ValueError(f"Expected 3D or 4D image array, got shape {arr.shape}")
    n_np, h_np, w_np, _ = batch.shape

    levels_np = [batch]
    for lv in range(1, n_levels):
        levels_np.append(_numpy_box_pyramid_level(batch, 1 << lv))
    stack_np = np.stack(levels_np, axis=0)  # (L, N, H, W, C)

    acuity_np = eccentricity_acuity_weights(
        h_np,
        w_np,
        fovy_deg=fovy_deg,
        gaze_uv=gaze_uv,
        half_resolution_deg=half_resolution_deg,
        xp=np,
    )
    if acuity_np.ndim == 2:
        acuity_np = np.broadcast_to(acuity_np[None, :, :], (n_np, h_np, w_np))
    lod_np = np.clip(
        np.log2(1.0 / np.maximum(acuity_np, np.float32(1e-6))),
        np.float32(0.0),
        np.float32(n_levels - 1),
    )
    idx_lo_np = np.clip(np.floor(lod_np).astype(np.intp), 0, n_levels - 1)
    idx_hi_np = np.clip(idx_lo_np + 1, 0, n_levels - 1)
    alpha_np = (lod_np - idx_lo_np.astype(np.float32))[..., None]

    val_lo_np = np.take_along_axis(stack_np, idx_lo_np[None, ..., None], axis=0)[0]
    val_hi_np = np.take_along_axis(stack_np, idx_hi_np[None, ..., None], axis=0)[0]
    out_np = ((1.0 - alpha_np) * val_lo_np + alpha_np * val_hi_np).astype(np.float32)
    return out_np[0] if unbatched_np else out_np


def binocular_vergence_obs(
    accessor: EnvAccessor,
    eye_site_ids: Any,
    target_pos: Any,
    **kwargs: Any,
) -> Any:
    """Compute vectorized binocular gaze-error and vergence geometry observation.

    Returns a 5-element float32 feature vector ``[cyclopean_distance, azimuth_err,
    elevation_err, vergence_angle, interpupillary_baseline]`` (or ``(N, 5)`` for
    batched ``mjlab`` GPU environments).

    Args:
        accessor: Backend-agnostic environment state accessor.
        eye_site_ids: Two-element sequence ``[left_eye_site, right_eye_site]`` of
            site indices or names.
        target_pos: Target Cartesian position ``(3,)`` or ``(N, 3)`` in world frame.
        **kwargs: Unused; accepted for uniform term call signature.

    Returns:
        Float32 array of shape ``(5,)`` (single env) or ``(N, 5)`` (batched).
    """
    xp = accessor.array_module()
    eye_pos = accessor.site_xpos(eye_site_ids)  # (2, 3) or (N, 2, 3)
    eye_mat = accessor.site_xmat(eye_site_ids)  # (2, 3, 3) or (N, 2, 3, 3)
    device = getattr(eye_pos, "device", None)
    eps = 1e-7

    left_pos = eye_pos[..., 0, :]
    right_pos = eye_pos[..., 1, :]
    cyclopean = 0.5 * (left_pos + right_pos)

    tgt = xp_asarray(xp, target_pos, dtype=eye_pos.dtype, device=device)
    rel_world = tgt - cyclopean

    # Cyclopean frame from averaged left/right site rotation matrices (+X right, +Y up, -Z optical forward).
    avg_mat = 0.5 * (eye_mat[..., 0, :, :] + eye_mat[..., 1, :, :])
    if getattr(xp, "__name__", "") == "torch":
        rel_local = xp.einsum("...ij,...i->...j", avg_mat, rel_world)
        dist = xp.linalg.norm(rel_world, dim=-1).clamp_min(eps)
        forward_depth = (-rel_local[..., 2]).clamp_min(eps)
        azimuth = xp.atan2(rel_local[..., 0], forward_depth)
        elevation = xp.atan2(rel_local[..., 1], forward_depth)

        v_l = tgt - left_pos
        v_r = tgt - right_pos
        n_l = v_l / xp.linalg.norm(v_l, dim=-1, keepdim=True).clamp_min(eps)
        n_r = v_r / xp.linalg.norm(v_r, dim=-1, keepdim=True).clamp_min(eps)
        cos_verg = (n_l * n_r).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        vergence = xp.acos(cos_verg)
        ipd = xp.linalg.norm(right_pos - left_pos, dim=-1)
        return xp.stack([dist, azimuth, elevation, vergence, ipd], dim=-1).to(
            dtype=xp.float32
        )

    rel_local_np = np.einsum("...ij,...i->...j", avg_mat, rel_world)
    dist_np = np.maximum(np.linalg.norm(rel_world, axis=-1), eps)
    forward_depth_np = np.maximum(-rel_local_np[..., 2], eps)
    azimuth_np = np.arctan2(rel_local_np[..., 0], forward_depth_np)
    elevation_np = np.arctan2(rel_local_np[..., 1], forward_depth_np)

    v_l_np = tgt - left_pos
    v_r_np = tgt - right_pos
    n_l_np = v_l_np / np.maximum(np.linalg.norm(v_l_np, axis=-1, keepdims=True), eps)
    n_r_np = v_r_np / np.maximum(np.linalg.norm(v_r_np, axis=-1, keepdims=True), eps)
    cos_verg_np = np.clip(np.sum(n_l_np * n_r_np, axis=-1), -1.0 + 1e-6, 1.0 - 1e-6)
    vergence_np = np.arccos(cos_verg_np)
    ipd_np = np.linalg.norm(right_pos - left_pos, axis=-1)
    return np.stack(
        [dist_np, azimuth_np, elevation_np, vergence_np, ipd_np], axis=-1
    ).astype(np.float32)
