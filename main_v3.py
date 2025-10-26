"""
TrackNetV3 Pipeline: Video → Ball Detection → Bounce Detection → Output Video

This is a standalone implementation following the structure of main.py (V1)
but using TrackNetV3 architecture and features.

Key differences from V1:
- Uses TrackNetV3 model (U-Net with skip connections)
- Supports background estimation
- Temporal sequence length: 8 frames (vs 3 in V1)
- Resolution: 512x288 (vs 640x360 in V1)
- Optional InpaintNet for trajectory rectification

Dependencies:
- tracknet_v3.py
- ball_detector_v3.py
- bounce_detector.py (reused from V1)
- TracknetV3/ckpts/TrackNet_best.pt
- TracknetV3/ckpts/InpaintNet_best.pt
- weights/CTB_Regression_Bounce.cbm
"""
import cv2
import torch
import argparse
import numpy as np
from pathlib import Path
from ball_detector_v3 import BallDetectorV3
from bounce_detector import BounceDetector


def read_video(path_video, batch_size=1000, start_frame=0, max_frames=None):
    """
    Read video in batches to avoid memory saturation

    Args:
        path_video: Path to video file
        batch_size: Number of frames to process at once
        start_frame: Frame index to start from (default: 0)
        max_frames: Maximum number of frames to process (default: None = all frames)

    Yields:
        frames: List of frames in current batch
        fps: Frames per second
        batch_info: Dict with 'start_frame', 'end_frame', 'total_frames'
    """
    cap = cv2.VideoCapture(path_video)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Set start position
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Calculate end frame
    end_frame = total_frames if max_frames is None else min(start_frame + max_frames, total_frames)

    frame_idx = start_frame
    while cap.isOpened() and frame_idx < end_frame:
        batch = []
        batch_start = frame_idx

        for _ in range(batch_size):
            if frame_idx >= end_frame:
                break

            ret, frame = cap.read()
            if ret:
                batch.append(frame)
                frame_idx += 1
            else:
                break

        if len(batch) == 0:
            break

        batch_info = {
            'start_frame': batch_start,
            'end_frame': frame_idx,
            'total_frames': end_frame
        }

        yield batch, fps, batch_info

    cap.release()


def draw_ball_trajectory(frame, ball_track, current_idx, window=10):
    """Draw ball trajectory on frame"""
    start_idx = max(0, current_idx - window)
    end_idx = min(len(ball_track), current_idx + window + 1)

    # Draw trajectory
    for i in range(start_idx, end_idx):
        if ball_track[i][0] is not None:
            x, y = int(ball_track[i][0]), int(ball_track[i][1])

            # Color based on time (blue=past, red=current, green=future)
            if i < current_idx:
                color = (255, 100, 0)  # Blue - past
                radius = 3
            elif i == current_idx:
                color = (0, 0, 255)  # Red - current
                radius = 8
            else:
                color = (0, 255, 100)  # Green - future
                radius = 3

            cv2.circle(frame, (x, y), radius, color, -1)

            # Draw connecting line
            if i > start_idx and ball_track[i-1][0] is not None:
                x_prev, y_prev = int(ball_track[i-1][0]), int(ball_track[i-1][1])
                cv2.line(frame, (x_prev, y_prev), (x, y), color, 2)

    return frame


def draw_bounce_marker(frame, ball_pos, bounce_type=None):
    """Draw bounce marker on frame"""
    if ball_pos[0] is None:
        return frame

    x, y = int(ball_pos[0]), int(ball_pos[1])

    # Bounce type colors and labels
    bounce_info = {
        None: ((0, 255, 255), "BOUNCE", 30),  # Yellow - unclassified
        0: ((0, 255, 0), "GROUND", 40),       # Green
        1: ((255, 0, 255), "WALL", 40),       # Magenta
        2: ((255, 255, 0), "HIT", 40),        # Cyan
        -1: ((128, 128, 128), "FALSE", 30),   # Gray
    }

    color, label, radius = bounce_info.get(bounce_type, ((0, 255, 255), "BOUNCE", 30))

    # Draw large circle for bounce
    cv2.circle(frame, (x, y), radius, color, 3)
    cv2.circle(frame, (x, y), radius + 5, color, 1)

    # Draw label
    cv2.putText(frame, label, (x - 30, y - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return frame


def process_video(input_video, output_video, ball_model_path, bounce_model_path,
                  seq_len=8, bg_mode='concat', bounce_threshold=0.45,
                  batch_size=1000, start_frame=0, max_frames=None):
    """
    Process video with TrackNetV3: detect ball, detect bounces, write output video

    Args:
        input_video: Path to input video
        output_video: Path to output video
        ball_model_path: Path to TrackNetV3 model checkpoint
        bounce_model_path: Path to bounce detection model
        seq_len: Temporal sequence length for TrackNetV3 (default: 8)
        bg_mode: Background mode ('concat', 'subtract', 'subtract_concat', '')
        bounce_threshold: Threshold for bounce detection
        batch_size: Number of frames per batch
        start_frame: Frame index to start from (default: 0)
        max_frames: Maximum number of frames to process (default: None = all frames)
    """
    # Initialize detectors
    print("=" * 60)
    print("TrackNetV3 Pipeline")
    print("=" * 60)
    print("\nInitializing models...")

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Note: seq_len and bg_mode will be auto-detected from checkpoint
    # User-provided values are ignored if they don't match the checkpoint
    ball_detector = BallDetectorV3(
        path_model=ball_model_path,
        seq_len=None,  # Auto-detect
        bg_mode=None,  # Auto-detect
        device=device
    )
    # The actual values are now stored in ball_detector
    seq_len = ball_detector.seq_len
    bg_mode = ball_detector.bg_mode
    print(f"✓ TrackNetV3 loaded (seq_len={seq_len}, bg_mode='{bg_mode}')")

    bounce_detector = BounceDetector(path_model=bounce_model_path)
    bounce_detector.threshold = bounce_threshold
    print(f"✓ Bounce detector loaded (threshold={bounce_threshold})")

    # PASS 1: Ball detection
    print("\n" + "=" * 60)
    print(f"[PASS 1/2] Ball Detection")
    print("=" * 60)
    print(f"Video: {input_video}")

    if start_frame > 0 or max_frames is not None:
        frames_info = f"Frames {start_frame}"
        frames_info += f"-{start_frame + max_frames}" if max_frames else "+"
        print(f"Range: {frames_info}")

    # Load all frames for ball detection
    all_frames = []
    fps = None
    height, width = None, None

    for batch_frames, batch_fps, batch_info in read_video(input_video, batch_size, start_frame, max_frames):
        fps = batch_fps
        if height is None:
            height, width = batch_frames[0].shape[:2]

        all_frames.extend(batch_frames)
        print(f"Loaded frames {batch_info['start_frame']}-{batch_info['end_frame']} / {batch_info['total_frames']}")

    print(f"\n✓ Loaded {len(all_frames)} frames ({width}x{height} @ {fps} fps)")

    # Run ball detection
    print("\nRunning TrackNetV3 ball detection...")
    ball_track = ball_detector.infer_model(all_frames)
    print(f"✓ Ball detected in {len(ball_track)} frames")

    # PASS 2: Bounce detection
    print("\n" + "=" * 60)
    print("[PASS 1/2] Bounce Detection")
    print("=" * 60)

    x_ball = [x[0] for x in ball_track]
    y_ball = [x[1] for x in ball_track]
    bounces = bounce_detector.predict(x_ball, y_ball)
    print(f"✓ Detected {len(bounces)} bounces at frames: {bounces}")

    # PASS 3: Write output video
    print("\n" + "=" * 60)
    print("[PASS 2/2] Writing Output Video")
    print("=" * 60)
    print(f"Output: {output_video}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))

    for frame_idx, frame in enumerate(all_frames):
        # Draw ball trajectory
        frame = draw_ball_trajectory(frame, ball_track, frame_idx, window=15)

        # Draw bounce marker if this frame is a bounce
        if frame_idx in bounces:
            frame = draw_bounce_marker(frame, ball_track[frame_idx], None)

        # Add frame info overlay
        cv2.putText(frame, f"Frame: {start_frame + frame_idx}/{start_frame + len(all_frames)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Bounces: {len(bounces)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"TrackNetV3 (seq={seq_len}, bg={bg_mode})", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        out.write(frame)

        if (frame_idx + 1) % 100 == 0:
            print(f"Written {frame_idx + 1}/{len(all_frames)} frames")

    out.release()

    # Summary
    print("\n" + "=" * 60)
    print("✓ PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Output video: {output_video}")
    print(f"Total frames: {len(all_frames)}")
    print(f"Total bounces: {len(bounces)}")
    print(f"Device used: {device}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='TrackNetV3 Ball Tracking and Bounce Detection Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python main_v3.py --input video.mp4 --output output.mp4

  # With custom models and parameters
  python main_v3.py \\
    --input video.mp4 \\
    --output output.mp4 \\
    --ball_model TracknetV3/ckpts/TrackNet_best.pt \\
    --seq_len 8 \\
    --bg_mode concat \\
    --bounce_threshold 0.45

  # Process specific frame range
  python main_v3.py \\
    --input video.mp4 \\
    --output output.mp4 \\
    --start_frame 100 \\
    --max_frames 500
        """
    )

    # Required arguments
    parser.add_argument('--input', type=str, required=True,
                        help='Input video path')
    parser.add_argument('--output', type=str, required=True,
                        help='Output video path')

    # Model paths
    parser.add_argument('--ball_model', type=str, default='TracknetV3/ckpts/TrackNet_best.pt',
                        help='Path to TrackNetV3 model checkpoint (default: TracknetV3/ckpts/TrackNet_best.pt)')
    parser.add_argument('--bounce_model', type=str, default='weights/CTB_Regression_Bounce.cbm',
                        help='Path to bounce detection model (default: weights/CTB_Regression_Bounce.cbm)')

    # TrackNetV3 parameters
    parser.add_argument('--seq_len', type=int, default=8,
                        help='Temporal sequence length (default: 8)')
    parser.add_argument('--bg_mode', type=str, default='concat',
                        choices=['', 'concat', 'subtract', 'subtract_concat'],
                        help='Background mode (default: concat)')

    # Detection parameters
    parser.add_argument('--bounce_threshold', type=float, default=0.45,
                        help='Bounce detection threshold (default: 0.45)')

    # Processing parameters
    parser.add_argument('--batch_size', type=int, default=1000,
                        help='Number of frames per batch for loading (default: 1000)')
    parser.add_argument('--start_frame', type=int, default=0,
                        help='Frame index to start from (default: 0)')
    parser.add_argument('--max_frames', type=int, default=None,
                        help='Maximum number of frames to process (default: None = all frames)')

    args = parser.parse_args()

    # Validate inputs
    if not Path(args.input).exists():
        print(f"Error: Input video not found: {args.input}")
        return

    if not Path(args.ball_model).exists():
        print(f"Error: Ball model not found: {args.ball_model}")
        print(f"Please download from TrackNetV3 and place in TracknetV3/ckpts/")
        return

    if not Path(args.bounce_model).exists():
        print(f"Error: Bounce model not found: {args.bounce_model}")
        return

    # Create output directory if needed
    output_dir = Path(args.output).parent
    if output_dir != Path('.') and not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    # Process video
    process_video(
        input_video=args.input,
        output_video=args.output,
        ball_model_path=args.ball_model,
        bounce_model_path=args.bounce_model,
        seq_len=args.seq_len,
        bg_mode=args.bg_mode,
        bounce_threshold=args.bounce_threshold,
        batch_size=args.batch_size,
        start_frame=args.start_frame,
        max_frames=args.max_frames
    )


if __name__ == '__main__':
    main()
