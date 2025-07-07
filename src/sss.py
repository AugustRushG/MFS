import os
import cv2


def sample_frame_from_videos(video_dir, output_dir, frame_type='middle'):
    """
    Sample one frame from each video in a directory and save it to output_dir.

    Args:
        video_dir (str): Path to the directory containing video files.
        output_dir (str): Path to the directory where sampled frames will be saved.
        frame_type (str): 'middle' (default) or 'first' frame to extract.
    """
    os.makedirs(output_dir, exist_ok=True)
    video_files = [f for f in os.listdir(video_dir) if f.lower().endswith(('.mp4', '.webm', '.avi', '.mov'))]

    for video_file in video_files:
        video_path = os.path.join(video_dir, video_file)
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames == 0:
            print(f"Skipping {video_file}, no frames found.")
            continue

        if frame_type == 'middle':
            frame_idx = total_frames // 2
        else:  # first
            frame_idx = 0

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = cap.read()

        if success:
            output_path = os.path.join(output_dir, f"{os.path.splitext(video_file)[0]}.jpg")
            cv2.imwrite(output_path, frame)
            print(f"Saved frame from {video_file} to {output_path}")
        else:
            print(f"Failed to read frame from {video_file}")

        cap.release()



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sample frames from videos.")
    parser.add_argument('--video_dir', type=str, required=True, help='Directory containing video files.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save sampled frames.')
    parser.add_argument('--frame_type', type=str, choices=['middle', 'first'], default='middle',
                        help='Type of frame to sample: "middle" or "first".')

    args = parser.parse_args()
    sample_frame_from_videos(args.video_dir, args.output_dir, args.frame_type)