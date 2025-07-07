import random
import json
import os 
import csv


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_NAME = '{:06d}.jpg'



def read_datalist_tennis(data_path, dataset_type, num_frames=100, audio=False):
    # Read JSON file
    file_path = f'{data_path}/{dataset_type}.json'
    with open(file_path, 'r') as f:
        clips = json.load(f)
    
    data_list = []
    count = 0
    for clip in clips:
        video_name = clip['video']
        events = clip['events']
        frames_labels = [(event['frame'], event['label']) for event in events]
        for event in events:
            # The frame where the event happens
            event_frame = event['frame']
            label = event['label']
            
            # Randomly choose a position for the event within the 100-frame clip.
            # For instance, if pos is 37, then the event_frame will be the 38th frame in the clip.
            pos = random.randint(0, num_frames - 1)
            # Compute the starting frame so that event_frame falls at the chosen position.
            start_frame = event_frame - pos
            # Create a list of frame paths for a clip of length num_frames.
            frames = []
            audios = []
            labels = []
            positions = []
            for i in range(num_frames):
                current_frame = start_frame + i
                frame_path = f'{data_path}/frames/{video_name}/{current_frame:06d}.jpg'
                if audio:
                    for j in range(-1, 2):  # [-1, 0, 1]
                        current_audio = current_frame + j
                        audio_path = f'{data_path}/audios/{video_name}/{current_audio:06d}.wav'
                        audios.append(audio_path)

                frames.append(frame_path)
                labels.append("empty")
                for frame, label in frames_labels:
                    if current_frame == frame:
                        labels[i]=label
                        positions.append(i)
            
            # Append the clip info to data_list.
            if audio:
                data_list.append({
                    'video': video_name,
                    'frames': frames,
                    'audios': audios,
                    'event_labels': labels,
                    'event_position': positions
                })
            else:
                data_list.append({
                    'video': video_name,
                    'frames': frames,
                    'audios': None,
                    'event_labels': labels,
                    'event_position': positions
                })
            count += 1
            
    print(f'Total events processed: {count}')
    return data_list

def read_datalist_tennis_eval(data_path, dataset_type, num_frames=100, audio=False, overlap_rate=0.5):
    # Read JSON file
    file_path = f'{data_path}/{dataset_type}.json'
    with open(file_path, 'r') as f:
        clips = json.load(f)
    
    data_list = []
    count = 0

    for clip in clips:
        video_name = clip['video']
        events = clip['events']
        # Create a dictionary mapping event frame to event label
        frames_labels = {event['frame']: event['label'] for event in events}
        num_frames_clip = clip['num_frames']
        stride = int(num_frames * (1 - overlap_rate))
        # Start the sliding window from a negative offset to include context before the first frame
        start_frame = int(-(num_frames * overlap_rate))
        end_frame = num_frames_clip + int(num_frames * overlap_rate)
        # Slide until the window end covers up to num_frames_clip plus extra context at the end
        # Adjust the condition to ensure each clip has `num_frames` frames.
        while start_frame <= end_frame - num_frames:
            frames = []
            labels = []
            for j in range(num_frames):
                frame_index = start_frame + j
                frame_path = f'{data_path}/frames/{video_name}/{frame_index:06d}.jpg'
                frames.append(frame_path)
                # Use the event label if it exists for this frame, otherwise mark as "empty"
                if frame_index in frames_labels:
                    labels.append(frames_labels[frame_index])
                else:
                    labels.append("empty")
            data_list.append({
                'video': video_name,
                'frames': frames,
                'start_frame': start_frame,
                'end_frame': start_frame + num_frames,
                'event_labels': labels,
            })
            count += 1
            start_frame += stride

    print(f'Total clips processed: {count}')
    return data_list


def read_datalist_fs(split, dataset_type, num_frames=100, audio=False):
    # Read JSON file
    if split == 'comp':
        file_path = f'../data/fs_comp/{dataset_type}.json'
    else:
        file_path = f'../data/fs_perf/{dataset_type}.json'
    frame_dir = "../data/fs_comp/frames"
    audio_dir = "../data/fs_comp/audios"
    with open(file_path, 'r') as f:
        clips = json.load(f)
    
    data_list = []
    count = 0
    for clip in clips:
        video_name = clip['video']
        events = clip['events']
        frames_labels = [(event['frame'], event['label']) for event in events]
        for event in events:
            # The frame where the event happens
            event_frame = event['frame']
            label = event['label']
            
            # Randomly choose a position for the event within the 100-frame clip.
            # For instance, if pos is 37, then the event_frame will be the 38th frame in the clip.
            pos = random.randint(0, num_frames - 1)
            # Compute the starting frame so that event_frame falls at the chosen position.
            start_frame = event_frame - pos
            # Create a list of frame paths for a clip of length num_frames.
            frames = []
            audios = []
            labels = []
            positions = []
            for i in range(num_frames):
                current_frame = start_frame + i
                frame_path = f'{frame_dir}/{video_name}/{current_frame:06d}.jpg'
                if audio:
                    for j in range(-1, 2):  # [-1, 0, 1]
                        current_audio = current_frame + j
                        audio_path = f'{audio_dir}/{video_name}/{current_audio:06d}.wav'
                        audios.append(audio_path)

                frames.append(frame_path)
                labels.append("empty")
                for frame, label in frames_labels:
                    if current_frame == frame:
                        labels[i]=label
                        positions.append(i)
            
            # Append the clip info to data_list.
            if audio:
                data_list.append({
                    'video': video_name,
                    'frames': frames,
                    'audios': audios,
                    'event_labels': labels,
                    'event_position': positions
                })
            else:
                data_list.append({
                    'video': video_name,
                    'frames': frames,
                    'audios': None,
                    'event_labels': labels,
                    'event_position': positions
                })
            count += 1
            
    print(f'Total events processed: {count}')
    return data_list

def read_datalist_fs_eval(split, dataset_type, num_frames=100, audio=False):
    # Read JSON file
    if split == 'comp':
        file_path = f'../data/fs_comp/{dataset_type}.json'
    else:
        file_path = f'../data/fs_perf/{dataset_type}.json'
    frame_dir = "../data/fs_comp/frames"
    audio_dir = "../data/fs_comp/audios"
    with open(file_path, 'r') as f:
        clips = json.load(f)
    
    data_list = []
    count = 0

    for clip in clips:
        video_name = clip['video']
        events = clip['events']
        # Create a dictionary mapping event frame to event label
        frames_labels = {event['frame']: event['label'] for event in events}
        num_frames_clip = clip['num_frames']
        
        # Start the sliding window from a negative offset to include context before the first frame
        current_frame = -(num_frames // 2)
        # Slide until the window end covers up to num_frames_clip plus extra context at the end
        # Adjust the condition to ensure each clip has `num_frames` frames.
        while current_frame <= num_frames_clip + (num_frames // 2) - num_frames:
            frames = []
            labels = []
            audios = []
            for j in range(num_frames):
                frame_index = current_frame + j
                frame_path = f'{frame_dir}/{video_name}/{frame_index:06d}.jpg'
                frames.append(frame_path)
                # Use the event label if it exists for this frame, otherwise mark as "empty"
                if frame_index in frames_labels:
                    labels.append(frames_labels[frame_index])
                else:
                    labels.append("empty")
                if audio:
                    for j in range (-1, 2):  # [-1, 0, 1]
                        current_audio = frame_index + j
                        audio_path = f'{audio_dir}/{video_name}/{current_audio:06d}.wav'
                        audios.append(audio_path)
            data_list.append({
                'video': video_name,
                'frames': frames,
                'audios': audios,
                'event_labels': labels,
            })
            count += 1
            current_frame += num_frames // 2

    print(f'Total clips processed: {count}')
    return data_list

def read_datalist_tta(data_path, dataset_type, num_frames=100):
    # Read JSON file
    file_path = f'{data_path}/{dataset_type}.json'
    with open(file_path, 'r') as f:
        rows = json.load(f)

    data_list = []
    count = 0

    frames_labels = [(int(row['image']), row['Event'], row['Game']) for row in rows]

    for row in rows:
        video_name = row['Game']
        event_frame = int(row['image'])

    
        # Create a list of frame paths for a clip of length num_frames.
        frames = []
        labels = []
        positions = []

        # Randomly choose a position for the event within the 100-frame clip.
        # For instance, if pos is 37, then the event_frame will be the 38th frame in the clip.
        pos = random.randint(0, num_frames - 1)
        # Compute the starting frame so that event_frame falls at the chosen position.
        start_frame = event_frame - pos
        # Create a list of frame paths for a clip of length num_frames.
        frames = []
        labels = []
        positions = []
        for i in range(num_frames):
            current_frame = start_frame + i
            frame_path = f'../data/tta_dataset/images/{video_name}/img_{current_frame:06d}.jpg'
            frames.append(frame_path)
            labels.append("empty")
            for frame, label, game in frames_labels:
                if current_frame == frame and game == video_name:
                    labels[i]=label
                    positions.append(i)
        
        # Append the clip info to data_list.
        data_list.append({
            'video': video_name,
            'frames': frames,
            'event_labels': labels,
            'event_position': positions
        })
        count += 1
            
    print(f'Total events processed: {count}')
    return data_list



def get_proximity_empty_frames(event_frames, all_frames, window=5):
    """
    Returns individual empty frames within ±`window` frames of any event.
    
    Args:
        event_frames (list): List of event frame indices (e.g., [25, 50, 75])
        all_frames (list): All frame indices in the clip (e.g., range(0, 100))
        window (int): Number of frames to consider on either side of an event
        
    Returns:
        list: Individual empty frames near events
    """
    proximity_empty = set()
    
    # For every event frame, collect neighbors
    event_frames_adjacent = event_frames.copy()
    for event in event_frames:
        event_frames_adjacent.append(event-1)
        event_frames_adjacent.append(event+1)

    for event in event_frames_adjacent:
        neighbors = set(range(event - window, event + window + 1))
        proximity_empty.update(neighbors)
    
    # Remove actual event frames and invalid indices
    valid_frames = set(all_frames)
    proximity_empty = (proximity_empty & valid_frames) - set(event_frames_adjacent)
    
    return sorted(list(proximity_empty))



def read_contra_tennis(data_path, dataset_type, num_frame=1):
    # Read JSON file
    file_path = f'{data_path}/{dataset_type}.json'
    with open(file_path, 'r') as f:
        clips = json.load(f)
    
    sport_label = 0
    data_list = []
    count = 0
    empty_event_count = 0
    half_window = num_frame  # e.g., 1 means ±1 → 3 total frames
    for clip in clips:
        video_name = clip['video']
        events = clip['events']
        num_frames_clip = clip['num_frames']
        events_frame = [events['frame'] for events in events]
        avail_empty_frame = get_proximity_empty_frames(events_frame, range(num_frames_clip), window=20)
        for event in events:
            # The frame where the event happens
            event_frame = event['frame']
            label = event['label']
            # Create a list of frame paths for a clip of length num_frames.
            frame_path = f'{data_path}/frames/{video_name}/{event_frame:06d}.jpg'
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = event_frame + i
                frame_path = f'{data_path}/frames/{video_name}/{current_frame:06d}.jpg'
                # frames.append(frame_path)
                # Append the clip info to data_list.
                data_list.append({
                    'frame': frame_path,
                    'event_label': (sport_label, label),
                })

                count += 1
                empty_event_count += 1

                avail_empty_frame_path = [f'{data_path}/frames/{video_name}/{empty_frame:06d}.jpg' for empty_frame in avail_empty_frame]
                data_list.append({
                    'empty_frame_paths': avail_empty_frame_path,
                    'event_label': (sport_label, 'tennis_empty'),
                })

                

    print(f'Tennis Total events processed: {count+empty_event_count}, event count: {count}, empty event count: {empty_event_count}')
    return data_list


def read_contra_soccer(data_path, dataset_type, num_frame=1):
    # Read JSON file
    file_path = f'{data_path}/{dataset_type}/labels/{dataset_type}.json'
    with open(file_path, 'r') as f:
        clips = json.load(f)
    sport_label = 1
    data_list = []
    count = 0
    empty_event_count = 0
    half_window = num_frame  # e.g., 1 means ±1 → 3 total frames
    for clip in clips:
        video_name = clip['video']
        events = clip['events']
        events_frame = [events['frame'] for events in events]
        num_frames_clip = clip['num_frames']
        avail_empty_frame = get_proximity_empty_frames(events_frame, range(num_frames_clip), window=20)
        for event in events:
            # The frame where the event happens
            event_frame = event['frame']
            label = event['label']
            # Create a list of frame paths for a clip of length num_frames.
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = event_frame + i
                frame_path = f'{data_path}/{dataset_type}/frames/{video_name}/{current_frame:06d}.jpg'
                # Append the clip info to data_list.
                data_list.append({
                    'frame': frame_path,
                    'event_label': (sport_label, label),
                })
                count += 1
                empty_event_count += 1

                avail_empty_frame_path = [f'{data_path}/frames/{video_name}/{empty_frame:06d}.jpg' for empty_frame in avail_empty_frame]
                data_list.append({
                    'empty_frame_paths': avail_empty_frame_path,
                    'event_label': (sport_label, 'soccer_empty'),
                })

            
    print(f'Soccer Total events processed: {count+empty_event_count}, event count: {count}, empty event count: {empty_event_count}')
    return data_list


def read_contra_tt(game_list, data_path, dataset_type, num_frame=1):
    """Get information of sequences of images based on events

    :param game_list: List of games (video names)
    """
    sport_label = 2
    annos_dir = os.path.join(data_path, dataset_type, 'annotations')
    images_dir = os.path.join(data_path, dataset_type, 'images')
    half_window = num_frame  # e.g., 1 means ±1 → 3 total frames
    data_list = []
    count = 0
    empty_event_count = 0
    for game_name in game_list:
        events_annos_path = os.path.join(annos_dir, game_name, 'events_markup.json')
        # Load events annotations
        json_events = open(events_annos_path)
        events_annos = json.load(json_events)
        event_frames = [
            int(frame_idx)
            for frame_idx, event_name in events_annos.items()
            if event_name != 'empty_event'
        ]
        smallest_frame, largest_frame = min(event_frames), max(event_frames)
        avail_empty_frame = get_proximity_empty_frames(event_frames, range(smallest_frame, largest_frame + 1), window=20)
        avail_empty_frame_path = [f'{images_dir}/{game_name}/img_{empty_frame:06d}.jpg' for empty_frame in avail_empty_frame]
        for event_frameidx, event_name in events_annos.items():
            event_frameidx = int(event_frameidx)
            
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = event_frameidx + i
                frame_path = f'{images_dir}/{game_name}/img_{current_frame:06d}.jpg'

                if event_name != 'empty_event':
                    count += 1
                    empty_event_count += 1
                    data_list.append({
                        'frame': frame_path,
                        'event_label': (sport_label, event_name),
                    })
            
                data_list.append({
                    'empty_frame_paths': avail_empty_frame_path,
                    'event_label': (sport_label,'tt_empty'),
                })

            
    print(f'TT Total events processed: {count+empty_event_count}, event count: {count}, empty event count: {empty_event_count}')
    return data_list


def read_contra_tta(game_list, data_path, dataset_type, num_frame=1, audio=False):
    annos_dir = os.path.join(data_path, dataset_type, 'annotations')
    images_dir = os.path.join(data_path, dataset_type, 'images')
    audios_dir = os.path.join(data_path, dataset_type, 'audios')
    skipped_frame = 0
    half_window = num_frame  # e.g., 1 means ±1 → 3 total frames
    data_list = []
    count = 0
    empty_event_count = 0

    for match_name in game_list:
        ball_annos_dir = os.path.join(annos_dir, match_name)
        match_image_dir = os.path.join(images_dir, match_name)
        match_audio_dir = os.path.join(audios_dir, match_name)

        for game in os.listdir(match_image_dir):
            game_annos_path = os.path.join(ball_annos_dir, game, 'labels.csv')
            game_image_path = os.path.join(match_image_dir, game)
            game_audio_path = os.path.join(match_audio_dir, game)
            
            # Load labels
            labels = []
            try:
                with open(game_annos_path, mode='r') as csv_file:
                    csv_reader = csv.DictReader(csv_file)  # Use DictReader to load as a list of dictionaries
                    for row in csv_reader:
                        labels.append(row)
            except FileNotFoundError:
                print(f"File not found: {game_annos_path}. Skipping...")
                continue
     
            for row in labels:
                file_name = row['img']
                image_name = os.path.basename(file_name)  # get image name 
                event_type = row.get('event-type')
                if empty_event_count >=1000 and event_type == 'Empty':
                    continue
                
                ball_frameidx = int(image_name[4:10])
                frame_path = os.path.join(game_image_path, f'img_{ball_frameidx:06d}.jpg')
                for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                    current_frame = ball_frameidx + i
                    frame_path = os.path.join(game_image_path, f'img_{current_frame:06d}.jpg')
                    # frames.append(frame_path)
                
                    if event_type == 'Bounce':
                        data_list.append({
                            'frame': frame_path,
                            'event_label': event_type,
                        })
                        count+=1
                    else:
                        event_type = 'tta_empty'
                        empty_event_count+=1
                        data_list.append({
                            'frame': frame_path,
                            'event_label': event_type,
                        })

    print(f'TTA Total events processed: {count+empty_event_count}, event count: {count}, empty event count: {empty_event_count}')

    return data_list


def read_contra_fs(split, dataset_type, num_frame=1):
    sport_label = 3
    # Read JSON file
    if split == 'comp':
        file_path = f'../data/fs_comp/{dataset_type}.json'
    else:
        file_path = f'../data/fs_perf/{dataset_type}.json'
    frame_dir = "../data/fs_comp/frames"
    audio_dir = "../data/fs_comp/audios"
    with open(file_path, 'r') as f:
        clips = json.load(f)
    
    data_list = []
    count = 0
    empty_event_count = 0
    half_window = num_frame  # e.g., 1 means ±1 → 3 total frames
    for clip in clips:
        video_name = clip['video']
        events = clip['events']
        num_frames_clip = clip['num_frames']
        events_frame = [events['frame'] for events in events]
        avail_empty_frame = [i for i in range(num_frames_clip) if i not in events_frame]
        for event in events:
            # The frame where the event happens
            event_frame = event['frame']
            label = event['label']
            # Create a list of frame paths for a clip of length num_frames.
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = event_frame + i
                frame_path = f'{frame_dir}/{video_name}/{current_frame:06d}.jpg'

                # Append the clip info to data_list.
                data_list.append({
                    'frame': frame_path,
                    'event_label': (sport_label, label),
                })
                count += 1

                empty_event_count += 1

                avail_empty_frame_path = [f'{frame_dir}/{video_name}/{empty_frame:06d}.jpg' for empty_frame in avail_empty_frame]
                data_list.append({
                    'empty_frame_paths': avail_empty_frame_path,
                    'event_label': (sport_label, 'fs_empty'),
                })

    print(f'FS Total events processed: {count+empty_event_count}, event count: {count}, empty event count: {empty_event_count}')
    return data_list

def test_read_pes_dataset():
    num_frames = 3
    tennis_data_list = read_datalist_tennis(data_path='../data/tennis', dataset_type='train', num_frames=num_frames)
    # soccer_data_list = read_datalist_tennis(data_path='../data/soccernet_ball/spotting-ball-2023', dataset_type='train', num_frames=num_frames)
    tta_data_list = read_datalist_tta(data_path='../data/tta_event', dataset_type='train', num_frames=num_frames)
    fs_comp_data_list = read_datalist_fs(split='comp', dataset_type='train', num_frames=num_frames)
    fs_perf_data_list = read_datalist_fs(split='perf', dataset_type='train', num_frames=num_frames)

    print(f"Total clips in tennis dataset: {len(tennis_data_list)}")
    # print(f"Total clips in soccer dataset: {len(soccer_data_list)}")
    print(f"Total clips in tta dataset: {len(tta_data_list)}")
    print(f"Total clips in fs_comp dataset: {len(fs_comp_data_list)}")
    print(f"Total clips in fs_perf dataset: {len(fs_perf_data_list)}")

    # print(f"""TTA data list example: {tta_data_list[0]}, video name: {tta_data_list[0]['video']}, 
    #       frame name: {tta_data_list[0]['frames'][0]}, event label: {tta_data_list[0]['event_labels'][0]}""")

def test_pes_eval():
    num_frames = 20
    tennis_data_list = read_datalist_tennis_eval(data_path='../data/tennis', dataset_type='test', num_frames=num_frames)
    # soccer_data_list = read_datalist_tennis(data_path='../data/soccernet_ball/spotting-ball-2023', dataset_type='train', num_frames=num_frames)
    tta_data_list = read_datalist_tta(data_path='../data/tta_event', dataset_type='test', num_frames=num_frames)
    fs_comp_data_list = read_datalist_fs_eval(split='comp', dataset_type='test', num_frames=num_frames)
    fs_perf_data_list = read_datalist_fs_eval(split='perf', dataset_type='test', num_frames=num_frames)

    print(f"Total clips in tennis dataset: {len(tennis_data_list)}")
    # print(f"Total clips in soccer dataset: {len(soccer_data_list)}")
    print(f"Total clips in tta dataset: {len(tta_data_list)}")
    print(f"Total clips in fs_comp dataset: {len(fs_comp_data_list)}")
    print(f"Total clips in fs_perf dataset: {len(fs_perf_data_list)}")

    print("tennis dataset example:")
    sample_id = 50
    print(f"""Tennis data list example: {tennis_data_list[sample_id]}, video name: {tennis_data_list[sample_id]['video']}, 
          frame name: {tennis_data_list[sample_id]['frames'][0]}, event label: {tennis_data_list[sample_id]['event_labels'][0]}""")
  


if __name__ == "__main__":

    from utils.audios_utils import extract_audio_paths, waveform_to_logmel, combine_wav_files, plot_multiple_log_mel, save_waveform, has_audio, print_meta_data
    from utils.images_utils import extract_image_paths, combine_images_in_grid
  
    test_pes_eval()

   