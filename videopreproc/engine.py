import os
import time
from typing import Optional
import torch
from .config import BITDEPTH_DICT, FPS_DICT
from .models import load_rapnet
from .io_yuv420 import read_yuv_frame, write_yuv_frames, get_yuv_frame_count
import concurrent.futures

def _parse_yuv_name(filename: str):
    """
    Parses the YUV file name to extract key, width, and height.
    
    Args:
        filename (str): The YUV file name (e.g., 'ArenaOfValor_1920x1080_60.yuv').
        
    Returns:
        key (str): The key derived from the file name.
        width (int): The width of the video.
        height (int): The height of the video.
    """
    stem = os.path.splitext(filename)[0]
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected yuv filename: {filename}")
    base = "_".join(parts[:-2])
    wh = parts[-2]
    fps_str = parts[-1]
    width, height = map(int, wh.split("x"))
    key = f"{base}_{wh}_{fps_str}"
    return key, width, height


class Preprocessor:
    def __init__(
        self,
        device: str = "cuda",
        num_blocks: int = 5,
        num_channels: int = 16,
        ckpt_path: str =None,
        bitdepth_dict=None,
        fps_dict=None,
    ):
        """
        Initializes the Preprocessor with the model loading and device setup.

        Args:
            device (str): The device to run the model on ('cuda', 'cuda:0', or 'cpu').
            num_blocks (int): The number of residual blocks in RAPNet.
            num_channels (int): The number of feature channels in RAPNet.
            ckpt_path (str): The path to the model checkpoint. If None, defaults to a relative path.
            bitdepth_dict (dict): A dictionary for bitdepth values by video sequence.
            fps_dict (dict): A dictionary for fps values by video sequence.
        """
        self.device = device
        # Use relative path to the model if no checkpoint path is provided
        self.ckpt_path = ckpt_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "ckpt.pth")
        
        # Load the RAPNet model
        self.model = load_rapnet(
            ckpt_path = self.ckpt_path,
            device=device,
            num_blocks=num_blocks,
            num_channels=num_channels,
        )
        self.bitdepth_dict = bitdepth_dict or BITDEPTH_DICT
        self.fps_dict = fps_dict or FPS_DICT

    def _process_one_file(
        self,
        input_file: str,
        output_file: str,
        batch_size: int = 4,
        seconds: Optional[float] = None,
    ):
        """
        Processes a single YUV file, reads frames, performs inference, and writes the results.

        Args:
            input_file (str): Path to the input YUV file.
            output_file (str): Path to save the output YUV file.
            batch_size (int): The number of frames to process in each batch.
            seconds (Optional[float]): If provided, only processes the first `seconds` seconds of the video.
        """
        filename = os.path.basename(input_file)
        key, width, height = _parse_yuv_name(filename)

        if key not in self.bitdepth_dict:
            raise KeyError(f"{key} not found in bitdepth_dict")
        bitdepth = self.bitdepth_dict[key]

        # Determine the number of frames to process
        if seconds is not None:
            if key not in self.fps_dict:
                raise KeyError(f"{key} not found in fps_dict")
            fps = self.fps_dict[key]
            num_frames = int(fps * seconds)
        else:
            num_frames = get_yuv_frame_count(input_file, width, height, bitdepth)

        # Prepare the output file (remove existing one to avoid appending)
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        if os.path.exists(output_file):
            os.remove(output_file)

        print(f"[Preprocessor] Processing {filename} | "
              f"{width}x{height}, bitdepth={bitdepth}, frames={num_frames}")

        frames_y = []
        frames_u = []
        frames_v = []
        frame_buffer = {}  # Buffer to store frames for sequential processing
        expected_frame = 0  # Keep track of the next frame to process

        # Use ThreadPoolExecutor for asynchronous frame reading
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future_frames = {executor.submit(read_yuv_frame, input_file, i, width, height, bitdepth, True): i for i in range(num_frames)}

            while expected_frame < num_frames:
                for future in concurrent.futures.as_completed(future_frames):
                    frame_index, y, u, v = future.result()

                    # Store the read frames in the buffer
                    frame_buffer[frame_index] = (y, u, v)

                    # Process frames in the correct order
                    while expected_frame in frame_buffer:
                        y, u, v = frame_buffer.pop(expected_frame)

                        # Convert to PyTorch tensors and add batch dimensions
                        y_t = torch.from_numpy(y).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
                        u_t = torch.from_numpy(u).unsqueeze(0).unsqueeze(0)
                        v_t = torch.from_numpy(v).unsqueeze(0).unsqueeze(0)

                        frames_y.append(y_t)
                        frames_u.append(u_t)
                        frames_v.append(v_t)

                        # Once batch is filled or last frame is reached, process the batch
                        if len(frames_y) == batch_size or expected_frame == num_frames - 1:
                            batch_y = torch.cat(frames_y, dim=0).to(self.device,non_blocking=True)  # (B,1,H,W)
                            batch_u = torch.cat(frames_u, dim=0).to(self.device,non_blocking=True)
                            batch_v = torch.cat(frames_v, dim=0).to(self.device,non_blocking=True)

                            with torch.no_grad():
                                enhanced_y, enhanced_u, enhanced_v = self.model(batch_y, batch_u, batch_v)

                            # Convert the enhanced frames back to numpy and write to the output
                            y_out = enhanced_y.squeeze(1).cpu().numpy()
                            u_out = batch_u.squeeze(1).cpu().numpy()
                            v_out = batch_v.squeeze(1).cpu().numpy()

                            write_yuv_frames(
                                y_out,
                                u_out,
                                v_out,
                                bitdepth=bitdepth,
                                file_path=output_file,
                                append=True,
                                denormalize=True,
                            )

                            frames_y, frames_u, frames_v = [], [], []

                        expected_frame += 1
                        break

        print(f"[Preprocessor] Done {filename} ")

    def process_file(
        self,
        input_file: str,
        output_file: str,
        batch_size: int = 4,
        seconds: Optional[float] = None,
    ):
        """
        Process a single YUV file.

        Args:
            input_file (str): Path to the input .yuv file.
            output_file (str): Path to save the output .yuv file.
            batch_size (int): Batch size for inference.
            seconds (Optional[float]): If provided, processes only the first `seconds` seconds.
        """
        self._process_one_file(
            input_file=input_file,
            output_file=output_file,
            batch_size=batch_size,
            seconds=seconds,
        )

    def process_folder(
        self,
        input_dir: str,
        output_dir: str,
        batch_size: int = 4,
        seconds: Optional[float] = None,
        exts=(".yuv",),
    ):
        """
        Process all YUV files in a directory.

        Args:
            input_dir (str): Input directory containing YUV files.
            output_dir (str): Output directory to save processed YUV files.
            batch_size (int): Batch size for inference.
            seconds (Optional[float]): Controls the duration for processing each video.
            exts (tuple): Extensions to filter files (default is .yuv).
        """
        os.makedirs(output_dir, exist_ok=True)
        files = sorted(os.listdir(input_dir))
        for fname in files:
            if not fname.lower().endswith(exts):
                continue
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, fname)
            self._process_one_file(
                input_file=in_path,
                output_file=out_path,
                batch_size=batch_size,
                seconds=seconds,
            )