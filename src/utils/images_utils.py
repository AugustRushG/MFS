import cv2
import os
import math
import numpy as np

def extract_image_paths(data_list, event_label, max_samples=5):
    image_paths = []
    for data in data_list:
        if data['event_label'] == event_label:
            # We assume each 'images' list contains paths for different frames, e.g., choose index 'frame_index'
            image_paths.append(data['frame'])
            if len(image_paths) >= max_samples:
                break
    return image_paths


def read_and_save_image(src_path, dst_path):
    """
    Reads an image from src_path and saves it to dst_path.

    Args:
        src_path (str): The file path to read the image from.
        dst_path (str): The file path to save the image to.
        
    Raises:
        FileNotFoundError: If the source image cannot be read.
        Exception: If saving the image fails.
    """
    # Read the image from the source path.
    image = cv2.imread(src_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image from: {src_path}")
    
    # Save the image to the destination path.
    success = cv2.imwrite(dst_path, image)
    if not success:
        raise Exception(f"Failed to save image to: {dst_path}")
    
    print(f"Image successfully saved to: {dst_path}")


def save_images(image_list, output_dir, prefix="img", extension=".jpg"):
    """
    Saves a list of images to an output directory.

    Args:
        image_list (list): List of images as NumPy arrays (e.g., those read via cv2.imread).
        output_dir (str): The directory where the images will be saved.
        prefix (str): The prefix to use for each filename (default: "img").
        extension (str): The file extension (default: ".jpg").

    Raises:
        ValueError: if any image in the list is None.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for idx, img in enumerate(image_list):
        if img is None:
            raise ValueError(f"Image at index {idx} is None. Please check your input images.")

        # Create a filename with a zero-padded index.
        filename = os.path.join(output_dir, f"{prefix}_{idx:04d}{extension}")
        success = cv2.imwrite(filename, img)
        if not success:
            print(f"Failed to save image: {filename}")
        else:
            print(f"Saved image to: {filename}")


def save_images_from_paths(image_paths, output_dir, prefix="img", extension=".jpg"):
    """
    Reads images from a list of file paths and saves them in the output directory.

    Args:
        image_paths (list of str): List of file paths for the images to be saved.
        output_dir (str): Directory to which the images will be saved.
        prefix (str): A prefix for the output filenames.
        extension (str): The file extension for the saved images.
    """
    # Create the output directory if it doesn't exist.
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for idx, img_path in enumerate(image_paths):
        # Read the image from disk.
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Could not load image from: {img_path}")
            continue

        # Construct the output filename. Zero-pad the index (e.g., img_0001.jpg).
        filename = os.path.join(output_dir, f"{prefix}_{idx:04d}{extension}")

        # Save the image.
        success = cv2.imwrite(filename, image)
        if success:
            print(f"Saved image to: {filename}")
        else:
            print(f"Failed to save image to: {filename}")


def combine_images_in_grid(image_paths, output_path, grid_columns=None):
    """
    Reads images from a list of file paths, arranges them in a grid, and saves the combined image.
    
    Args:
        image_paths (list of str): List of image file paths.
        output_path (str): Path to save the combined image.
        grid_columns (int, optional): Number of columns in the grid. If None, it is set to ceil(sqrt(n)).
    
    Returns:
        combined_image (np.ndarray): The combined image.
    """
    # Read images from the paths.
    images = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"Warning: Could not read image from: {path}")
        else:
            images.append(img)
    
    if not images:
        raise ValueError("No images were loaded, please check the input paths.")
    
    # Optionally, ensure all images are the same size.
    # Here we'll assume they are, or you can resize them if needed.
    height, width, channels = images[0].shape
    
    # Determine grid layout.
    n_images = len(images)
    if grid_columns is None:
        grid_columns = math.ceil(math.sqrt(n_images))
    grid_rows = math.ceil(n_images / grid_columns)
    
    # Create a blank canvas to hold the grid.
    combined_image = np.zeros((grid_rows * height, grid_columns * width, channels), dtype=images[0].dtype)
    
    # Place each image in the grid.
    for idx, img in enumerate(images):
        row = idx // grid_columns
        col = idx % grid_columns
        # Optionally: Resize img to (height, width) if it's not already that size.
        if img.shape[0] != height or img.shape[1] != width:
            img = cv2.resize(img, (width, height))
        combined_image[row*height:(row+1)*height, col*width:(col+1)*width, :] = img

    # Save the combined image to disk.
    success = cv2.imwrite(output_path, combined_image)
    if success:
        print(f"Combined image saved to {output_path}")
    else:
        print(f"Failed to save combined image to {output_path}")
    
    return combined_image