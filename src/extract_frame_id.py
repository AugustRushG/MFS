import cv2
import os

def extract_frame(video_path, frame_index, output_path=None):
    """
    Extracts the frame at `frame_index` from `video_path` and saves it.

    Args:
        video_path (str): Path to the video file.
        frame_index (int): Index of the frame to extract (0-based).
        output_path (str): Where to save the frame. If None, saves in the same folder.

    Returns:
        bool: True if successful, False otherwise.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return False

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_index >= total_frames or frame_index < 0:
        print(f"Error: frame_index {frame_index} out of range (0 to {total_frames-1})")
        return False

    # Go to the desired frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    if not ret:
        print(f"Error: Cannot read frame at index {frame_index}")
        return False

    if output_path is None:
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_path = f"{base}_frame_{frame_index}.jpg"

    cv2.imwrite(output_path, frame)
    print(f"Frame {frame_index} saved as {output_path}")

    cap.release()
    return True


if __name__ == "__main__":
    # Example usage
    video = "/home/s224705071/github/AS_PED/data/tta_event/videos/24Paralympics_FRA_F10_Yang_AUS_v_Alexandre_BRA_game_2.mp4"
    frame_idx = 502
    save_to = None  # or specify a path: "output.jpg"

    extract_frame(video, frame_idx, save_to)
