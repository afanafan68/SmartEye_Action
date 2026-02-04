import numpy as np
import os

# Path to a sample output file
npy_path = "output/features/student_0/segment_0000.npy"

if not os.path.exists(npy_path):
    print(f"File not found: {npy_path}")
    print("Please check if main.py has finished processing at least one file.")
    exit()

print(f"Loading {npy_path}...")
try:
    data = np.load(npy_path)
    print("========================================")
    print(f"Data Shape: {data.shape}")
    print(f"Data Type:  {data.dtype}")
    print("========================================")

    # Basic stats
    print(f"Min value: {np.min(data)}")
    print(f"Max value: {np.max(data)}")
    
    # Check for empty frames (all zeros)
    # Each frame has shape (25, 4)
    # Sum over axes 1 and 2 to get sum per frame
    frame_sums = np.sum(np.abs(data), axis=(1, 2))
    zero_frames = np.where(frame_sums == 0)[0]
    print(f"Total Frames: {len(data)}")
    print(f"Zero Frames (Detection Failed): {len(zero_frames)}")
    
    if len(zero_frames) > 0:
        print(f"First 5 zero frames indices: {zero_frames[:5]}")
    else:
        print("Good! No empty frames found (all frames have some detection).")

    # Sample data
    print("\nSample Data (First Frame, First 3 Keypoints [x, y, z, vis]):")
    print(data[0, :3, :])

    print("\nVerification Complete.")
    
except Exception as e:
    print(f"Error loading or analyzing file: {e}")
