from typing import Tuple
import numpy as np
import os


def read_yuv_frame(
    file_path: str,
    frame_index: int,
    width: int,
    height: int,
    bitdepth: int,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read one frame (Y, U, V) from a YUV420 file.

    Returns:
        y: (H, W)
        u: (H/2, W/2)
        v: (H/2, W/2)
        dtype: float32 if normalize=True, else uint8/uint16
    """
    if bitdepth == 10:
        frame_size_pixels = width * height * 3
        dtype = np.uint16
        div = 1023.0
    elif bitdepth == 8:
        frame_size_pixels = width * height * 3 // 2
        dtype = np.uint8
        div = 255.0
    else:
        raise ValueError(f"Unsupported bitdepth: {bitdepth}")

    with open(file_path, "rb") as f:
        f.seek(frame_size_pixels * frame_index)
        raw = np.fromfile(f, dtype=dtype, count=frame_size_pixels // (2 if bitdepth == 10 else 1))

    y_pixels = width * height
    uv_pixels = (width // 2) * (height // 2)

    y = raw[0:y_pixels].reshape((height, width))
    u = raw[y_pixels : y_pixels + uv_pixels].reshape((height // 2, width // 2))
    v = raw[y_pixels + uv_pixels : y_pixels + 2 * uv_pixels].reshape(
        (height // 2, width // 2)
    )

    if normalize:
        y = y.astype(np.float32) / div
        u = u.astype(np.float32) / div
        v = v.astype(np.float32) / div

    return frame_index, y, u, v


def write_yuv_frames(
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    bitdepth: int,
    file_path: str,
    append: bool = True,
    denormalize: bool = True,
):
    """
    Append one or multiple frames (Y, U, V) to a YUV420 file.

    Args:
        y: (N, H, W) or (H, W)
        u: (N, H/2, W/2) or (H/2, W/2)
        v: (N, H/2, W/2) or (H/2, W/2)
    """
    if y.ndim == 2:
        y = y[None, ...]
        u = u[None, ...]
        v = v[None, ...]
    assert y.shape[0] == u.shape[0] == v.shape[0], "Batch size mismatch."

    num_frames = y.shape[0]

    if bitdepth == 10:
        max_val = 1023.0
        dtype = np.uint16
    elif bitdepth == 8:
        max_val = 255.0
        dtype = np.uint8
    else:
        raise ValueError(f"Unsupported bitdepth: {bitdepth}")

    mode = "ab" if append else "wb"

    with open(file_path, mode) as f:
        for i in range(num_frames):
            y_frame = y[i]
            u_frame = u[i]
            v_frame = v[i]

            if denormalize:
                y_frame = (y_frame * max_val)
                u_frame = (u_frame * max_val)
                v_frame = (v_frame * max_val)

            y_frame = np.clip(y_frame, 0, max_val).astype(dtype)
            u_frame = np.clip(u_frame, 0, max_val).astype(dtype)
            v_frame = np.clip(v_frame, 0, max_val).astype(dtype)

            f.write(y_frame.tobytes())
            f.write(u_frame.tobytes())
            f.write(v_frame.tobytes())


def get_yuv_frame_count(file_path, width, height, bitdepth=8):
    file_size = os.path.getsize(file_path)
    
    if bitdepth == 8:
        frame_size = width * height * 3 // 2
    elif bitdepth == 10:
        frame_size = width * height * 3
    else:
        raise ValueError("Unsupported bit depth. Only 8 and 10-bit are supported.")

    frame_count = file_size // frame_size
    return frame_count