import cv2
import os
from glob import glob
import moviepy


def make_folder(folder_path):
    if not os.path.isdir(folder_path):
        os.makedirs(folder_path)

def extract_images_from_videos(video_path, out_images_dir):
    video_fn = os.path.basename(video_path)[:-4]

    make_folder(out_images_dir)

    video_cap = cv2.VideoCapture(video_path)
    if not video_cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return

    n_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f_width = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    f_height = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'Processing video: {video_fn}.mp4')
    print(f'Number of frames: {n_frames}, Width: {f_width}, Height: {f_height}')

    frame_idx = 0
    while frame_idx < n_frames:
        ret, img = video_cap.read()
        if not ret:
            print(f"Warning: Failed to read frame {frame_idx} from video {video_path}")
            break

        image_path = os.path.join(out_images_dir, f'img_{frame_idx:06d}.jpg')
        if os.path.isfile(image_path):
            # Image already exists, skip writing but continue extracting
            print(f"Frame {frame_idx} already exists. Skipping...")
        else:
            success = cv2.imwrite(image_path, img)
            if not success:
                print(f"Error: Failed to write frame {frame_idx} to {image_path}")
                # Optionally, you can choose to break or continue based on your needs
                # break

        frame_idx += 1

    video_cap.release()
    print(f'Done extracting frames from: {video_path}')


def extract_audios_from_videos(video_path, out_audios_dir):
    video_fn = os.path.basename(video_path)[:-4]
    make_folder(out_audios_dir)

    video_cap = cv2.VideoCapture(video_path)
    if not video_cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return

    n_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f_width = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    f_height = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'Processing video: {video_fn}.mp4')
    print(f'Number of frames: {n_frames}, Width: {f_width}, Height: {f_height}')

    if out_audios_dir is not None:
        try:
            video_clip = moviepy.VideoFileClip(video_path)
            audio_clip = video_clip.audio
            audio_fps = audio_clip.fps
            video_fps = video_clip.fps
            segment_duration = 1.0 / video_fps
            print(f"{video_name} -- audio segment duration: {segment_duration:.3f} sec")
            for n in range(n_frames):
                t_start = n * segment_duration
                t_end = t_start + segment_duration
                if t_end > video_clip.duration:
                    t_end = video_clip.duration
                # Extract the subclip of audio for this time segment.
                audio_segment = audio_clip.subclipped(t_start, t_end)
                audio_path = os.path.join(out_audios_dir, '{:06d}.wav'.format(n))
                audio_segment.write_audiofile(audio_path, fps=audio_fps)
            video_clip.close()
        except Exception as e:
            print(f"Error extracting audio for {video_name}: {e}")

    print('{} - complete (frames and audio extracted)'.format(video_name))


if __name__ == '__main__':
    dataset_dir = '../data/tta_event'
    game_name = '24Paralympics_FRA_F9_Lei_AUS_v_Xiong_CHN'
    for dataset_type in ['training', 'test']:
        # Construct paths
        video_dir = os.path.join(dataset_dir, dataset_type, 'videos')  # Directory for videos
        game_dir = os.path.join(video_dir, game_name)  # Replace 'game_name' with the actual game folder name or variable
        
        for video_file in os.listdir(game_dir):
            video_name = os.path.splitext(video_file)[0]
            out_images_dir = os.path.join(dataset_dir, dataset_type, 'images', game_name, video_name)  # Directory for images
            out_audios_dir = os.path.join(dataset_dir, dataset_type, 'audios', game_name, video_name)  # Directory for audios
            video_path = os.path.join(game_dir, video_file)
            if video_file.lower().endswith(('.mp4', '.avi', '.mkv')):  # Add other formats if needed
                # print(video_path)
                # print(out_images_dir)
                extract_images_from_videos(video_path, out_images_dir)
                # extract_audios_from_videos(video_path, out_audios_dir)
        
       