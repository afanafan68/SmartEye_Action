import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
import config
from concurrent.futures import ProcessPoolExecutor
import MP
from tri_stream_fusion_model import TriStreamFusionModel
import multiprocessing

# Define Classes
# 5 classes: listening, lookingar, playing, speaking, writing
CLASS_NAMES = sorted(['listening', 'lookingar', 'playing', 'speaking', 'writing'])
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

def extract_features_step():
    """
    Step 1: Extract features from videos in Action-5 dataset using MediaPipe.
    """
    print("=========================================")
    print("   Step 1: Feature Extraction (MediaPipe)")
    print("=========================================")
    
    video_root = config.ACTION_DATASET_PATH
    feature_root = config.TRAIN_FEATURE_OUTPUT_DIR
    
    if not os.path.exists(video_root):
        print(f"Error: Dataset path not found: {video_root}")
        return False

    tasks = []
    print(f"Scanning dataset at: {video_root}")
    
    for class_name in CLASS_NAMES:
        class_video_dir = os.path.join(video_root, class_name)
        class_feature_dir = os.path.join(feature_root, class_name)
        
        if not os.path.exists(class_video_dir):
            print(f"Warning: Class directory not found: {class_video_dir}")
            continue
            
        # Ensure output directory exists
        os.makedirs(class_feature_dir, exist_ok=True)
        
        files = [f for f in os.listdir(class_video_dir) if f.endswith('.mp4') or f.endswith('.avi')]
        print(f"  - Class '{class_name}': Found {len(files)} videos.")
        
        for f in files:
            video_path = os.path.join(class_video_dir, f)
            # Save as .npy in the corresponding class folder in feature_root
            save_path = os.path.join(class_feature_dir, os.path.splitext(f)[0] + '.npy')
            
            # Check if already exists to skip
            if not os.path.exists(save_path):
                tasks.append((video_path, save_path))
    
    total_tasks = len(tasks)
    print(f"Total videos to process: {total_tasks}")
    
    if total_tasks == 0:
        print("All features extracted or no videos found.")
        return True

    # Run extraction in parallel
    # Use 75% of CPU cores to be safe
    max_workers = max(1, min(multiprocessing.cpu_count() - 2, 12))
    print(f"Starting extraction with {max_workers} processes...")
    
    success_count = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # MP.process_single_video_safe now accepts a tuple (video_path, save_path)
        results = list(tqdm(executor.map(MP.process_single_video_safe, tasks), total=total_tasks, unit="video"))
        success_count = sum(results)
        
    print(f"Extraction completed. Success: {success_count}/{total_tasks}")
    return True

class ActionDataset(Dataset):
    def __init__(self, feature_root):
        self.samples = []
        self.feature_root = feature_root
        
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(feature_root, class_name)
            if not os.path.exists(class_dir):
                continue
            
            label = CLASS_TO_IDX[class_name]
            files = [f for f in os.listdir(class_dir) if f.endswith('.npy')]
            
            for f in files:
                self.samples.append((os.path.join(class_dir, f), label))
                
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        data = np.load(path) # Shape: (Frames, 25, 4)
        
        # Preprocessing: Only keep x, y, z (drop visibility)
        data = data[:, :, :3]
        
        # Padding / Truncation to ensure fixed frame count (180)
        target_frames = 180
        frames, nodes, coords = data.shape
        
        if frames > target_frames:
            data = data[:target_frames]
        elif frames < target_frames:
            # Zero padding
            padding = np.zeros((target_frames - frames, nodes, coords), dtype=data.dtype)
            data = np.concatenate((data, padding), axis=0)
            
        # Convert to float32 tensor
        data_tensor = torch.from_numpy(data).float()
        return data_tensor, label

def train_step():
    """
    Step 2: Train the TriStreamFusionModel.
    """
    print("\n=========================================")
    print("   Step 2: Model Training")
    print("=========================================")
    
    # 1. Setup Dataset and DataLoader
    feature_root = config.TRAIN_FEATURE_OUTPUT_DIR
    full_dataset = ActionDataset(feature_root)
    
    total_samples = len(full_dataset)
    if total_samples == 0:
        print("Error: No training data found. Please check feature extraction.")
        return
    
    print(f"Total samples: {total_samples}")
    
    # Split: 80% Train, 20% Val
    train_size = int(0.8 * total_samples)
    val_size = total_samples - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    BATCH_SIZE = 16
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0) # num_workers=0 for Windows compatibility/safety
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Train set: {train_size}, Val set: {val_size}")
    
    # 2. Setup Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    model = TriStreamFusionModel(num_classes=len(CLASS_NAMES))
    model.to(device)
    
    # 3. Optimization
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 4. Training Loop
    EPOCHS = 50
    best_acc = 0.0
    
    weights_dir = os.path.join(config.BASE_DIR, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    save_path = os.path.join(weights_dir, "best_action_fusion.pt")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        print(f"Epoch {epoch+1}: Train Acc={train_acc:.2f}% (Loss={train_loss:.4f}) | Val Acc={val_acc:.2f}% (Loss={val_loss:.4f})")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved Best Model: {save_path}")
            
    print("\nTraining Finished!")
    print(f"Best Validation Accuracy: {best_acc:.2f}%")
    print(f"Model saved to: {save_path}")

def main():
    # Step 1
    if extract_features_step():
        # Step 2
        train_step()

if __name__ == "__main__":
    # Windows support for multiprocessing
    multiprocessing.freeze_support()
    main()
