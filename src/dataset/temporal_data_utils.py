import json
import os
import random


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
        event_frames_adjacent.append(event-2)
        event_frames_adjacent.append(event+1)
        event_frames_adjacent.append(event+2)

    for event in event_frames_adjacent:
        neighbors = set(range(event - window, event + window + 1))
        proximity_empty.update(neighbors)
    
    # Remove actual event frames and invalid indices
    valid_frames = set(all_frames)
    proximity_empty = (proximity_empty & valid_frames) - set(event_frames_adjacent)
    
    return sorted(list(proximity_empty))


def read_temporal_contra_tennis(data_path, dataset_type, num_frame=2):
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
            frame_paths = []
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = event_frame + i
                frame_path = f'{data_path}/frames/{video_name}/{current_frame:06d}.jpg'
                frame_paths.append(frame_path)
            data_list.append({
                'frame_paths': frame_paths,
                'event_label': (sport_label, label),
            })

            count += 1


            empty_frame_paths = []
            random_empty_frame =random.choice(avail_empty_frame)
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = random_empty_frame + i
                frame_path = f'{data_path}/frames/{video_name}/{current_frame:06d}.jpg'
                empty_frame_paths.append(frame_path)

            data_list.append({
                'frame_paths': empty_frame_paths,
                'event_label': (sport_label, 'tennis_empty'),
            })

            empty_event_count += 1

                

    print(f'Tennis Total events processed: {count+empty_event_count}, event count: {count}, empty event count: {empty_event_count}')
    return data_list


def read_temporal_contra_soccer(data_path, dataset_type, num_frame=1):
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
            frame_paths = []
            # Create a list of frame paths for a clip of length num_frames.
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = event_frame + i
                frame_path = f'{data_path}/{dataset_type}/frames/{video_name}/{current_frame:06d}.jpg'
                # Append the clip info to data_list.
                frame_paths.append(frame_path)
            data_list.append({
                'frame_paths': frame_paths,
                'event_label': (sport_label, label),
            })
            count += 1

            empty_frame_paths = []
            random_empty_frame = random.choice(avail_empty_frame)
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = random_empty_frame + i
                frame_path = f'{data_path}/{dataset_type}/frames/{video_name}/{current_frame:06d}.jpg'
                empty_frame_paths.append(frame_path)

            data_list.append({
                'frame_paths': empty_frame_paths,
                'event_label': (sport_label, 'soccer_empty'),
            })
            empty_event_count += 1

            
    print(f'Soccer Total events processed: {count+empty_event_count}, event count: {count}, empty event count: {empty_event_count}')
    return data_list


def read_temporal_contra_tt(game_list, data_path, dataset_type, num_frame=1):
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
       
        for event_frameidx, event_name in events_annos.items():
            event_frameidx = int(event_frameidx)
            
            frame_paths = []
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = event_frameidx + i
                frame_path = f'{images_dir}/{game_name}/img_{current_frame:06d}.jpg'
                frame_paths.append(frame_path)

            if event_name != 'empty_event':
                data_list.append({
                    'frame_paths': frame_paths,
                    'event_label': (sport_label, event_name),
                })
                count += 1

            random_empty_frame = random.choice(avail_empty_frame)
            empty_frame_paths = []

            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = random_empty_frame + i
                frame_path = f'{images_dir}/{game_name}/img_{current_frame:06d}.jpg'
                empty_frame_paths.append(frame_path)
            data_list.append({
                'frame_paths': empty_frame_paths,
                'event_label': (sport_label, 'tt_empty'),
            })
            empty_event_count += 1

            
    print(f'TT Total events processed: {count+empty_event_count}, event count: {count}, empty event count: {empty_event_count}')
    return data_list


def read_temporal_contra_tta(game_list, data_path, dataset_type, num_frame=1, audio=False):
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


def read_temporal_contra_fs(split, dataset_type, num_frame=1):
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
            frame_paths = []
            for i in range(-half_window, half_window + 1):  # [-1, 0, 1]
                current_frame = event_frame + i
                frame_path = f'{frame_dir}/{video_name}/{current_frame:06d}.jpg'
                frame_paths.append(frame_path)
            # Append the clip info to data_list.
            data_list.append({
                'frame_paths': frame_paths,
                'event_label': (sport_label, label),
            })
            count += 1

            empty_frame_paths = []
            random_empty_frame = random.choice(avail_empty_frame)
            for i in range(-half_window, half_window + 1):
                current_frame = random_empty_frame + i
                frame_path = f'{frame_dir}/{video_name}/{current_frame:06d}.jpg'
                empty_frame_paths.append(frame_path)
            data_list.append({
                'frame_paths': empty_frame_paths,
                'event_label': (sport_label, 'fs_empty'),
            })
            empty_event_count += 1
            

    print(f'FS Total events processed: {count+empty_event_count}, event count: {count}, empty event count: {empty_event_count}')
    return data_list



if __name__ == "__main__":
    # Example usage
    tt_train_game_list = ['game_1', 'game_2', 'game_3', 'game_4', 'game_5']
    num_frames = 2
    tennis_data_list = read_temporal_contra_tennis(data_path='/home/s224705071/github/AS_PED/data/tennis', dataset_type='train', num_frame=num_frames)
    soccer_data_list = read_temporal_contra_soccer(data_path='/home/s224705071/github/AS_PED/data/soccernet_ball/spotting-ball-2023', dataset_type='train',num_frame=1)
    tt_data_list = read_temporal_contra_tt(game_list=tt_train_game_list, data_path="../data/tt", dataset_type='training')
    fs_comp_data_list = read_temporal_contra_fs(split='comp', dataset_type='train', num_frame=num_frames)
    fs_perf_data_list = read_temporal_contra_fs(split='perf', dataset_type='train', num_frame=num_frames)

    print(tennis_data_list[0]['frame_paths'], tennis_data_list[0]['event_label'])