#!/usr/bin/env python3

import os
import argparse
import cv2
import moviepy
from tqdm import tqdm
from multiprocessing import Pool
cv2.setNumThreads(0)

from e2e.dataset import read_fps

RECALC_FPS_ONLY = False
FRAME_RETRY_THRESHOLD = 1000

TARGET_HEIGHT = 224
TARGET_WIDTH = 398


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('video_dir', help='Path to the downloaded videos')
    parser.add_argument('-o', '--out_dir', help='Path to write frames and audio. Dry run if None.')
    parser.add_argument('--sample_fps', type=int, default=2)
    parser.add_argument('--recalc_fps', action='store_true')
    parser.add_argument('-j', '--num_workers', type=int, default=os.cpu_count() // 4)
    return parser.parse_args()


def get_duration(video_path):
    # Using MoviePy to get video duration.
    return moviepy.VideoFileClip(video_path).duration


def worker(args):
    video_name, video_path, frames_out_dir, audios_out_dir, sample_fps = args

    def get_stride(src_fps):
        if sample_fps <= 0:
            return 1
        else:
            return int(src_fps / sample_fps)

    # Open video with OpenCV for frame extraction.
    vc = cv2.VideoCapture(video_path)
    fps = vc.get(cv2.CAP_PROP_FPS)
    num_frames = int(vc.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(vc.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(vc.get(cv2.CAP_PROP_FRAME_HEIGHT))

    oh = TARGET_HEIGHT
    ow = TARGET_WIDTH

    time_in_s = get_duration(video_path)

    # Define subdirectories for frames and audios if out_dir is provided.
    if frames_out_dir is not None:
        # Each video will have its own folder under out_dir.
        fps_path = os.path.join(frames_out_dir, 'fps.txt')

        # Skip if fps file already exists (unless re-calculation is desired).
        if not RECALC_FPS_ONLY:
            if os.path.exists(fps_path):
                print('Already done:', video_name)
                vc.release()
                return
        else:
            if os.path.exists(fps_path) and str(read_fps(frames_out_dir)) == str(fps / get_stride(fps)):
                print('FPS is already consistent:', video_name)
                vc.release()
                return
            else:
                print('Inconsistent FPS:', video_name)

        os.makedirs(frames_out_dir, exist_ok=True)
        os.makedirs(audios_out_dir, exist_ok=True)
    else:
        frames_out_dir = None
        audios_out_dir = None
        fps_path = None

    # Frame extraction.
    not_done = True
    out_frame_num = 0
    i = 0
    while not_done:
        stride = get_stride(fps)
        est_out_fps = fps / stride
        print('{} -- effective fps: {} (stride: {})'.format(video_name, est_out_fps, stride))
        while True:
            ret, frame = vc.read()
            if not ret:
                # Error in decoding: if i != num_frames, then maybe metadata is off.
                if i != num_frames:
                    print('Failed to decode: {} -- {} / {}'.format(video_path, i, num_frames))
                    if i + FRAME_RETRY_THRESHOLD < num_frames:
                        num_frames = i
                        adj_fps = num_frames / time_in_s
                        if get_stride(adj_fps) == stride:
                            # Stride remains the same; finish extraction.
                            not_done = False
                        else:
                            print('Retrying:', video_path)
                            vc.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            fps = adj_fps
                    else:
                        not_done = False
                else:
                    not_done = False
                break

            if i % stride == 0:
                if not RECALC_FPS_ONLY:
                    if frame.shape[0] != oh or frame.shape[1] != ow:
                        frame = cv2.resize(frame, (ow, oh))
                    if frames_out_dir is not None:
                        frame_path = os.path.join(frames_out_dir, '{:06d}.jpg'.format(out_frame_num))
                        cv2.imwrite(frame_path, frame)
                out_frame_num += 1
            i += 1
        not_done = False  # Ensure we exit the outer loop.
    vc.release()

    out_fps = fps / get_stride(fps)
    if fps_path is not None:
        with open(fps_path, 'w') as fp:
            fp.write(str(out_fps))
    print('{} - done with frame extraction ({} frames)'.format(video_name, out_frame_num))

    # --- Audio Extraction: Segment audio aligning with frames ---
    # Here we extract an audio segment for every extracted frame.
    # Each segment duration is: segment_duration = 1.0 / effective_fps.
    if audios_out_dir is not None:
        try:
            video_clip = moviepy.VideoFileClip(video_path)
            audio_clip = video_clip.audio
            effective_fps = fps / get_stride(fps)
            segment_duration = 1.0 / effective_fps
            print(f"{video_name} -- audio segment duration: {segment_duration:.3f} sec")
            for n in range(out_frame_num):
                t_start = n * segment_duration
                t_end = t_start + segment_duration
                if t_end > video_clip.duration:
                    t_end = video_clip.duration
                # Extract the subclip of audio for this time segment.
                audio_segment = audio_clip.subclipped(t_start, t_end)
                audio_path = os.path.join(audios_out_dir, '{:06d}.wav'.format(n))
                audio_segment.write_audiofile(audio_path, fps=48000)
            video_clip.close()
        except Exception as e:
            print(f"Error extracting audio for {video_name}: {e}")

    print('{} - complete (frames and audio extracted)'.format(video_name))


def main(video_dir, out_dir, num_workers, sample_fps=None, recalc_fps=False):
    global RECALC_FPS_ONLY
    RECALC_FPS_ONLY = recalc_fps

    worker_args = []
    for league in os.listdir(video_dir):
        league_dir = os.path.join(video_dir, league)
        if not os.path.isdir(league_dir):
            continue  # Skip files
        for season in os.listdir(league_dir):
            season_dir = os.path.join(league_dir, season)
            for game in os.listdir(season_dir):
                game_dir = os.path.join(season_dir, game)
                for video_file in os.listdir(game_dir):
                    if video_file.endswith('224p.mkv'):  # use 224p videos
                        video_name = os.path.splitext(video_file)[0].replace('_224p', '')
                        worker_args.append((
                            os.path.join(league, season, game, video_file),
                            os.path.join(game_dir, video_file),
                            os.path.join(out_dir,'frames', league, season, game, video_name),
                            os.path.join(out_dir,'audios', league, season, game, video_name),
                            sample_fps
                        ))
    with Pool(num_workers) as p:
        for _ in tqdm(p.imap_unordered(worker, worker_args), total=len(worker_args)):
            pass
    print('Done!')


if __name__ == '__main__':
    main(**vars(get_args()))
