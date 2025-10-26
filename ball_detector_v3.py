"""
Ball Detector for TrackNetV3
Adapted from TracknetV1 ball_detector.py with TrackNetV3 features
"""
import torch
import cv2
import numpy as np
from scipy.spatial import distance
from rich.progress import track, Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from tracknet_v3 import get_model


class BallDetectorV3:
    """
    Ball detector using TrackNetV3 architecture

    Key differences from V1:
    - Uses temporal sequences (default 8 frames vs 3)
    - Supports background estimation and multiple bg_modes
    - Resolution: 512x288 (vs 640x360 in V1)
    - Output: seq_len channels (one heatmap per frame in sequence)
    """

    def __init__(self, path_model=None, seq_len=None, bg_mode=None, device='cuda'):
        """
        Initialize TrackNetV3 ball detector

        Args:
            path_model: Path to TrackNet checkpoint (.pt file)
            seq_len: Length of temporal sequence (default: auto-detect from checkpoint)
            bg_mode: Background mode (default: auto-detect from checkpoint)
                     Options: '', 'concat', 'subtract', 'subtract_concat'
            device: Device to run inference on ('cuda', 'mps', 'cpu')
        """
        self.device = device
        self.width = 512
        self.height = 288
        self.background = None

        if path_model:
            # Load checkpoint to auto-detect parameters
            checkpoint = torch.load(path_model, map_location=device)

            # Get state dict
            state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint

            # Auto-detect seq_len and bg_mode from checkpoint if not provided
            if seq_len is None or bg_mode is None:
                # Get input channels from first conv layer
                first_conv_weight = state_dict['down_block_1.conv_1.conv.weight']
                in_channels = first_conv_weight.shape[1]

                # Get output channels to determine seq_len
                output_weight = state_dict['predictor.weight']
                out_channels = output_weight.shape[0]

                detected_seq_len = out_channels

                # Detect bg_mode based on in_channels and seq_len
                if in_channels == detected_seq_len * 3:
                    detected_bg_mode = ''  # RGB only
                elif in_channels == (detected_seq_len + 1) * 3:
                    detected_bg_mode = 'concat'  # RGB + background
                elif in_channels == detected_seq_len:
                    detected_bg_mode = 'subtract'  # Difference frames
                elif in_channels == detected_seq_len * 4:
                    detected_bg_mode = 'subtract_concat'  # RGB + difference
                else:
                    raise ValueError(f"Cannot auto-detect bg_mode from in_channels={in_channels}, seq_len={detected_seq_len}")

                # Use detected values if not provided
                if seq_len is None:
                    seq_len = detected_seq_len
                    print(f"Auto-detected seq_len: {seq_len}")

                if bg_mode is None:
                    bg_mode = detected_bg_mode
                    print(f"Auto-detected bg_mode: '{bg_mode}'")

                # Warn if user-provided values don't match
                if seq_len != detected_seq_len:
                    print(f"WARNING: Provided seq_len={seq_len} doesn't match checkpoint={detected_seq_len}")
                    print(f"Using checkpoint value: {detected_seq_len}")
                    seq_len = detected_seq_len

            # Set attributes
            self.seq_len = seq_len
            self.bg_mode = bg_mode

            # Create model with detected parameters
            self.model = get_model('TrackNet', seq_len=self.seq_len, bg_mode=self.bg_mode)
            self.model.load_state_dict(state_dict)
            self.model = self.model.to(device)
            self.model.eval()

            print(f"✓ Model loaded: seq_len={self.seq_len}, bg_mode='{self.bg_mode}', in_channels={in_channels}")
        else:
            # No checkpoint, use defaults or provided values
            self.seq_len = seq_len if seq_len is not None else 8
            self.bg_mode = bg_mode if bg_mode is not None else 'concat'
            self.model = get_model('TrackNet', seq_len=self.seq_len, bg_mode=self.bg_mode)
            print(f"Model initialized without weights: seq_len={self.seq_len}, bg_mode='{self.bg_mode}'")

    def estimate_background(self, frames, max_samples=1800):
        """
        Estimate background using median of sampled frames

        Args:
            frames: List of video frames
            max_samples: Maximum number of frames to sample

        Returns:
            background: Median background image (height, width, 3)
        """
        print(f"Estimating background from {len(frames)} frames...")

        # Sample frames uniformly
        if len(frames) > max_samples:
            indices = np.linspace(0, len(frames)-1, max_samples, dtype=int)
            sampled_frames = [frames[i] for i in indices]
        else:
            sampled_frames = frames

        # Resize frames and compute median
        resized_frames = []
        for frame in track(sampled_frames, description="Sampling frames"):
            resized = cv2.resize(frame, (self.width, self.height))
            resized_frames.append(resized)

        # Compute median across frames
        frame_stack = np.array(resized_frames, dtype=np.float32)
        background = np.median(frame_stack, axis=0).astype(np.uint8)

        print(f"✓ Background estimated (shape: {background.shape})")
        return background

    def prepare_input(self, frames, start_idx):
        """
        Prepare input tensor for TrackNet from frame sequence

        Args:
            frames: List of frames (resized to 512x288)
            start_idx: Starting index in frames list

        Returns:
            Input tensor ready for model (1, C, H, W)
        """
        # Extract sequence of frames
        seq_frames = []
        for i in range(self.seq_len):
            if start_idx + i < len(frames):
                seq_frames.append(frames[start_idx + i])
            else:
                # Pad with last frame if sequence extends beyond video
                seq_frames.append(frames[-1])

        seq_frames = np.array(seq_frames, dtype=np.float32) / 255.0  # Normalize to [0, 1]

        # Apply background mode
        if self.bg_mode == 'concat':
            # Concatenate background as additional channel group
            bg = self.background.astype(np.float32) / 255.0
            bg = np.expand_dims(bg, axis=0)  # (1, H, W, 3)
            seq_frames = np.concatenate([seq_frames, bg], axis=0)  # (seq_len+1, H, W, 3)

        elif self.bg_mode == 'subtract':
            # Subtract background and use only difference
            bg = self.background.astype(np.float32) / 255.0
            seq_frames = np.abs(seq_frames - bg)  # (seq_len, H, W, 3)
            # Convert to grayscale
            seq_frames = np.mean(seq_frames, axis=-1, keepdims=True)  # (seq_len, H, W, 1)

        elif self.bg_mode == 'subtract_concat':
            # RGB + difference frame
            bg = self.background.astype(np.float32) / 255.0
            diff_frames = np.abs(seq_frames - bg)
            diff_frames = np.mean(diff_frames, axis=-1, keepdims=True)  # (seq_len, H, W, 1)
            seq_frames = np.concatenate([seq_frames, diff_frames], axis=-1)  # (seq_len, H, W, 4)

        # Reshape to (C, H, W) format: channels = seq_len * channels_per_frame
        seq_frames = seq_frames.transpose(0, 3, 1, 2)  # (seq_len, C, H, W)
        seq_frames = seq_frames.reshape(-1, self.height, self.width)  # (seq_len*C, H, W)

        # Add batch dimension
        inp = np.expand_dims(seq_frames, axis=0)  # (1, C, H, W)

        return torch.from_numpy(inp).float()

    def postprocess(self, heatmap, prev_pred, scale_x, scale_y, max_dist=80):
        """
        Extract ball coordinates from heatmap using TrackNetV3's method

        Args:
            heatmap: Single frame heatmap (H, W) with values in [0, 1]
            prev_pred: Previous prediction [x, y]
            scale_x: Scale factor for x coordinate
            scale_y: Scale factor for y coordinate
            max_dist: Maximum distance from previous detection

        Returns:
            x, y: Ball coordinates in original resolution (or None, None)
        """
        # TrackNetV3's approach: threshold at 0.5, find largest contour
        binary_mask = (heatmap > 0.5).astype(np.uint8)

        # Check if there's any activation
        if np.amax(binary_mask) == 0:
            return None, None

        # Find all contours
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return None, None

        # Find largest contour by area
        max_area = 0
        max_contour = None
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > max_area:
                max_area = area
                max_contour = contour

        if max_contour is None:
            return None, None

        # Get bounding box of largest contour
        bbox_x, bbox_y, bbox_w, bbox_h = cv2.boundingRect(max_contour)

        # Get center of bounding box
        cx = bbox_x + bbox_w / 2
        cy = bbox_y + bbox_h / 2

        # Scale to original resolution
        cx_scaled = cx * scale_x
        cy_scaled = cy * scale_y

        # Filter by distance from previous prediction if available
        if prev_pred[0] is not None:
            dist = distance.euclidean((cx_scaled, cy_scaled), prev_pred)
            if dist > max_dist:
                return None, None

        return cx_scaled, cy_scaled

    def infer_model(self, frames, batch_size=16):
        """
        Run TrackNetV3 on video frames

        Args:
            frames: List of video frames (original resolution)
            batch_size: Number of sequences to process at once (not used in this simple version)

        Returns:
            ball_track: List of (x, y) coordinates for each frame
        """
        # Calculate scale factors
        original_height, original_width = frames[0].shape[:2]
        scale_x = original_width / self.width
        scale_y = original_height / self.height

        # Estimate background if needed
        if self.bg_mode in ['concat', 'subtract', 'subtract_concat']:
            self.background = self.estimate_background(frames)

        # Resize all frames upfront
        print("Resizing frames...")
        resized_frames = []
        for frame in track(frames, description="Preprocessing"):
            resized = cv2.resize(frame, (self.width, self.height))
            resized_frames.append(resized)

        # Initialize tracking
        ball_track = [(None, None)] * (self.seq_len - 1)  # Padding for first frames
        prev_pred = [None, None]

        print(f"Running TrackNetV3 inference (seq_len={self.seq_len})...")
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
        )
        progress.start()
        task_id = progress.add_task("[cyan]Inference", total=len(frames) - self.seq_len + 1)

        for start_idx in range(len(frames) - self.seq_len + 1):
            # Prepare input sequence
            inp = self.prepare_input(resized_frames, start_idx)

            # Run model
            with torch.no_grad():
                out = self.model(inp.to(self.device))  # (1, seq_len, H, W)

            # Extract prediction for the last frame in the sequence
            # (or middle frame for better temporal context)
            output_idx = self.seq_len - 1  # Last frame
            heatmap = out[0, output_idx].detach().cpu().numpy()  # (H, W)

            # Postprocess to get coordinates
            x_pred, y_pred = self.postprocess(heatmap, prev_pred, scale_x, scale_y)
            prev_pred = [x_pred, y_pred]
            ball_track.append((x_pred, y_pred))

            progress.update(task_id, advance=1)

        progress.stop()

        return ball_track

    def infer_model_sliding(self, frames, stride=1):
        """
        Run TrackNetV3 with sliding window (for temporal ensemble)

        Args:
            frames: List of video frames
            stride: Stride for sliding window (1 = overlapping predictions)

        Returns:
            ball_track: List of (x, y) coordinates
        """
        # This is a simplified version. Full temporal ensemble would require
        # averaging overlapping predictions (as in TrackNetV3's predict.py)

        # For now, use simple sliding window with stride
        original_height, original_width = frames[0].shape[:2]
        scale_x = original_width / self.width
        scale_y = original_height / self.height

        if self.bg_mode in ['concat', 'subtract', 'subtract_concat']:
            self.background = self.estimate_background(frames)

        print("Resizing frames...")
        resized_frames = []
        for frame in track(frames, description="Preprocessing"):
            resized = cv2.resize(frame, (self.width, self.height))
            resized_frames.append(resized)

        # Initialize output
        ball_track = []
        prev_pred = [None, None]

        print(f"Running TrackNetV3 inference with stride={stride}...")
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
        )
        progress.start()
        task_id = progress.add_task("[cyan]Inference", total=len(frames))

        for frame_idx in range(len(frames)):
            # Determine which sequence this frame belongs to
            seq_start = max(0, frame_idx - self.seq_len + 1)

            if seq_start + self.seq_len > len(frames):
                # Pad at the end
                ball_track.append((None, None))
                progress.update(task_id, advance=1)
                continue

            # Prepare input
            inp = self.prepare_input(resized_frames, seq_start)

            # Run model
            with torch.no_grad():
                out = self.model(inp.to(self.device))  # (1, seq_len, H, W)

            # Get heatmap for current frame
            output_idx = frame_idx - seq_start
            heatmap = out[0, output_idx].detach().cpu().numpy()

            # Postprocess
            x_pred, y_pred = self.postprocess(heatmap, prev_pred, scale_x, scale_y)
            prev_pred = [x_pred, y_pred]
            ball_track.append((x_pred, y_pred))

            progress.update(task_id, advance=1)

        progress.stop()

        return ball_track
