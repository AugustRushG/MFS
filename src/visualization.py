from e2e.e2e_model import E2EModel as OfficialE2EModel, OwnE2EModel
from ptflops import get_model_complexity_info
import json
import torch
import numpy as np
import random
from collections import defaultdict
import matplotlib.pyplot as plt

# read json file
def read_json_file(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data


def read_tta_dataset(file, distance):
    total_events_in_windows = 0
    event_count = 0
    video_event_frames = defaultdict(list)

    # Step 1: Flatten all frames by video (only for game_1 and game_2)
    for element in file:
        if element['video'].endswith('game_1') or element['video'].endswith('game_2'):
            video = element['video']
            for event in element['events']:
                video_event_frames[video].append(event['frame'])

    # Sort for optional efficiency
    for video in video_event_frames:
        video_event_frames[video].sort()

    # Step 2: Process only events from game_1 and game_2
    for element in file:
        if element['video'].endswith('game_1') or element['video'].endswith('game_2'):
            video = element['video']
            frames_in_video = video_event_frames[video]

            for event in element['events']:
                frame = event['frame']
                start = frame - distance
                end = frame + distance

                # Count how many other events fall in this ±50 window
                count = sum(1 for f in frames_in_video if start <= f <= end)

                # Optional: exclude the current event itself
                count -= 1

                total_events_in_windows += count
                event_count += 1

    # Final average
    if event_count > 0:
        avg_events_per_100_frame_window = total_events_in_windows / event_count
        print(f"Average number of events in ±50 frame window (game_1 & game_2): {avg_events_per_100_frame_window:.2f}")
    else:
        print("No events found in game_1 or game_2.")

    return avg_events_per_100_frame_window



def read_dataset_data(file, distance):
    total_events_in_windows = 0
    event_count = 0
    video_event_frames = defaultdict(list)

    for element in file:
        video = element['video']
        for event in element['events']:
            video_event_frames[video].append(event['frame'])


    # Sort for optional efficiency
    for video in video_event_frames:
        video_event_frames[video].sort()

    # Step 2: Process only events from game_1 and game_2
    for element in file:
        video = element['video']
        frames_in_video = video_event_frames[video]

        for event in element['events']:
            frame = event['frame']
            start = frame - distance
            end = frame + distance
            # Count how many other events fall in this ±50 window
            count = sum(1 for f in frames_in_video if start <= f <= end)
            

            # Optional: exclude the current event itself
            count -= 1

            total_events_in_windows += count
            event_count += 1
    # Final average
    if event_count > 0:
        avg_events_per_100_frame_window = total_events_in_windows / event_count
    else:
        avg_events_per_100_frame_window = 0.0
    return avg_events_per_100_frame_window


train_file = read_json_file('../data/tta_event/train.json')
val_file = read_json_file('../data/tta_event/val.json')
test_file = read_json_file('../data/tta_event/test.json')

total_file= train_file + val_file + test_file

tennis_train_file = read_json_file('../data/tennis/train.json')
tennis_val_file = read_json_file('../data/tennis/val.json')
tennis_test_file = read_json_file('../data/tennis/test.json')
tennis_total_file = tennis_train_file + tennis_val_file + tennis_test_file

fs_comp_train_file = read_json_file('../data/fs_comp/train.json')
fs_comp_val_file = read_json_file('../data/fs_comp/val.json')
fs_comp_test_file = read_json_file('../data/fs_comp/test.json')
fs_comp_total_file = fs_comp_train_file + fs_comp_val_file + fs_comp_test_file

fs_perf_train_file = read_json_file('../data/fs_perf/train.json')
fs_perf_val_file = read_json_file('../data/fs_perf/val.json')
fs_perf_test_file = read_json_file('../data/fs_perf/test.json')
fs_perf_total_file = fs_perf_train_file + fs_perf_val_file + fs_perf_test_file

finediving_train_file = read_json_file('../data/finediving/train.json')
finediving_val_file = read_json_file('../data/finediving/val.json')
finediving_test_file = read_json_file('../data/finediving/test.json')
finediving_total_file = finediving_train_file + finediving_val_file + finediving_test_file

dataset_list = [
    (tennis_total_file, 'Tennis'),
    (fs_comp_total_file, 'FS'),
    # (fs_perf_total_file, 'FS Performance'),
    (finediving_total_file, 'Fine Diving'),
]

distance_list = [25, 50, 75, 100, 125]
tta_avg_events = []
for distance  in distance_list:
    print(f"Distance: ±{distance} frames")
    avg_events = read_tta_dataset(train_file, distance)
    print(f"Average events in ±{distance} frame window: {avg_events:.2f}\n")
    tta_avg_events.append(avg_events)

other_datasets = {}
for file, dataset_name in dataset_list:
    print(f"Dataset: {dataset_name}")
    other_datasets[dataset_name] = []
    for distance in distance_list:
        avg_events = read_dataset_data(file, distance)
        print(f"  Average events in ±{distance} frame window: {avg_events:.2f}")
        other_datasets[dataset_name].append(avg_events)

    print()


distance_list = [50, 100, 150, 200, 250]
print(tta_avg_events)
print(other_datasets)

# Create plot
plt.figure(figsize=(6, 4))

# Plot TTA
plt.plot(distance_list, tta_avg_events, marker='o', linewidth=2, label='TTA (Ours)', color='orange')

# Plot others
for dataset_name, event_values in other_datasets.items():
    plt.plot(distance_list, event_values, marker='o', linewidth=1.5, label=dataset_name)

# Labels and formatting
plt.xlabel("Window Size (Frames)", fontsize=10)
plt.ylabel("Average Events in Window", fontsize=10)
plt.title("Event Density vs. Temporal Window Size", fontsize=11)
plt.xticks(fontsize=9)
plt.yticks(fontsize=9)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=9)
plt.tight_layout()

# Save as PDF
plt.savefig("event_density_vs_window.pdf", format='pdf')
plt.show()