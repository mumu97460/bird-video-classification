import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import cv2
import numpy as np
import random
import os
from pathlib import Path

def format_frames(frame, output_size):
    """
    Pad and resize an image from a video.
    
    Args:
        frame: Image that needs to resized and padded. 
        output_size: Pixel size of the output frame image.

    Return:
        Formatted frame with padding of specified output size.
    """
    # Check if frame is valid
    if frame is None:
        # Return a blank frame of the correct size
        return np.zeros((output_size[0], output_size[1], 3), dtype=np.float32)
    
    frame = frame / 255.0  # Normalize to [0, 1]
    
    # Resize with padding
    h, w = frame.shape[:2]
    target_h, target_w = output_size
    
    # Calculate scaling factor
    scale = min(target_h / h, target_w / w)
    
    # Calculate new dimensions
    new_h, new_w = int(h * scale), int(w * scale)
    
    # Resize image
    resized = cv2.resize(frame, (new_w, new_h))
    
    # Create padded image
    padded = np.zeros((target_h, target_w, 3), dtype=np.float32)
    
    # Calculate padding
    pad_h = (target_h - new_h) // 2
    pad_w = (target_w - new_w) // 2
    
    # Place the resized image in the center of the padded image
    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w, :] = resized
    
    return padded

def frames_from_video_file(video_path, n_frames, output_size=(224, 224), frame_step=15):
    """
    Creates frames from each video file present for each category.

    Args:
        video_path: File path to the video.
        n_frames: Number of frames to be created per video file.
        output_size: Pixel size of the output frame image.
        frame_step: Step size between frames.

    Return:
        An NumPy array of frames in the shape of (n_frames, height, width, channels).
    """
    # Read each video frame by frame
    result = []
    try:
        src = cv2.VideoCapture(str(video_path))  
        
        # Check if video was opened successfully
        if not src.isOpened():
            print(f"Warning: Could not open video file: {video_path}")
            # Create n_frames of blank frames
            blank_frame = np.zeros((output_size[0], output_size[1], 3), dtype=np.float32)
            return np.array([blank_frame] * n_frames)

        video_length = src.get(cv2.CAP_PROP_FRAME_COUNT)
        
        # Handle videos with 0 or invalid frame count
        if video_length <= 0:
            print(f"Warning: Invalid frame count ({video_length}) for video: {video_path}")
            # Create n_frames of blank frames
            blank_frame = np.zeros((output_size[0], output_size[1], 3), dtype=np.float32)
            return np.array([blank_frame] * n_frames)

        need_length = 1 + (n_frames - 1) * frame_step

        if need_length > video_length:
            start = 0
        else:
            max_start = video_length - need_length
            start = random.randint(0, max_start + 1)

        src.set(cv2.CAP_PROP_POS_FRAMES, start)
        # ret is a boolean indicating whether read was successful, frame is the image itself
        ret, frame = src.read()
        
        if not ret or frame is None:
            print(f"Warning: Could not read first frame from video: {video_path}")
            blank_frame = np.zeros((output_size[0], output_size[1], 3), dtype=np.float32)
            return np.array([blank_frame] * n_frames)
            
        formatted_frame = format_frames(frame, output_size)
        result.append(formatted_frame)

        for _ in range(n_frames - 1):
            for _ in range(frame_step):
                ret, frame = src.read()
            if ret and frame is not None:
                frame = format_frames(frame, output_size)
                result.append(frame)
            else:
                # Use a zero frame if we can't read any more frames
                result.append(np.zeros_like(result[0]))
        
        result = np.array(result)[..., [2, 1, 0]]  # Convert BGR to RGB
        
    except Exception as e:
        print(f"Error processing video {video_path}: {str(e)}")
        # Create n_frames of blank frames
        blank_frame = np.zeros((output_size[0], output_size[1], 3), dtype=np.float32)
        result = np.array([blank_frame] * n_frames)
    
    finally:
        # Make sure to release the video capture object
        if 'src' in locals() and src is not None:
            if hasattr(src, 'isOpened') and src.isOpened():
                src.release()
            
    return result

class VideoDataset(Dataset):
    def __init__(self, path, n_frames, transform=None, training=False):
        """
        Args:
            path: Path to the directory containing video files.
            n_frames: Number of frames to extract from each video.
            transform: Transformations to apply to the frames.
            training: Boolean to determine if training dataset is being created.
        """
        self.path = Path(path)
        self.n_frames = n_frames
        self.transform = transform
        self.training = training
        self.class_names = sorted([p.name for p in self.path.iterdir() if p.is_dir()])
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        # Find all video files
        self.video_paths = []
        for video_extension in ['.mp4', '.avi']:
            self.video_paths.extend(list(self.path.glob(f"*/*{video_extension}")))
        
        self.labels = [self.class_to_idx[p.parent.name] for p in self.video_paths]
        
        # Shuffle if training
        if training:
            combined = list(zip(self.video_paths, self.labels))
            random.shuffle(combined)
            self.video_paths, self.labels = zip(*combined)
            self.video_paths = list(self.video_paths)
            self.labels = list(self.labels)
            
        self.to_tensor = transforms.ToTensor() if transform is None else transform
        
        # Keep track of error videos
        self.error_videos = set()

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        try:
            video_path = str(self.video_paths[idx])
            video = frames_from_video_file(video_path, self.n_frames)
            
            # Convert each frame to tensor
            if isinstance(self.to_tensor, transforms.ToTensor):
                video = [self.to_tensor(frame) for frame in video]
                video = torch.stack(video)
            else:
                video_transformed = []
                for frame in video:
                    frame_tensor = self.to_tensor(frame)
                    video_transformed.append(frame_tensor)
                video = torch.stack(video_transformed)
                
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return video, label
            
        except Exception as e:
            print(f"Error loading video at index {idx}, path {self.video_paths[idx]}: {str(e)}")
            self.error_videos.add(str(self.video_paths[idx]))
            
            # Create a blank video with the right dimensions as fallback
            blank_frame = np.zeros((224, 224, 3), dtype=np.float32)
            blank_video = np.array([blank_frame] * self.n_frames)
            
            # Convert blank video to tensor
            if isinstance(self.to_tensor, transforms.ToTensor):
                blank_video = [self.to_tensor(frame) for frame in blank_video]
                blank_video = torch.stack(blank_video)
            else:
                video_transformed = []
                for frame in blank_video:
                    frame_tensor = self.to_tensor(frame)
                    video_transformed.append(frame_tensor)
                blank_video = torch.stack(video_transformed)
            
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return blank_video, label

def get_data_loaders(config):
    """
    Crée et retourne les dataloaders pour l'entraînement, la validation et le test.
    
    Args:
        config: Dictionnaire de configuration avec les paramètres d'entraînement.
        
    Returns:
        train_loader, val_loader, test_loader: DataLoaders pour les ensembles d'entraînement, validation et test.
    """
    data_path = config['data']['dataset_path']
    batch_size = config['data']['batch_size']
    n_frames = config['data']['n_frames']
    num_workers = config['data']['num_workers']
    
    # Transformations de base
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Créer les datasets
    train_dataset = VideoDataset(Path(data_path) / 'train', n_frames, transform=transform, training=True)
    val_dataset = VideoDataset(Path(data_path) / 'val', n_frames, transform=transform, training=False)
    test_dataset = VideoDataset(Path(data_path) / 'test', n_frames, transform=transform, training=False)
    
    # Créer les dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset.class_names