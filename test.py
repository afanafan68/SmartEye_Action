import numpy as np

try:
    print("Loading NTU60_CS.npz...")
    data = np.load('NTU60_CS.npz', mmap_mode='r')
    print("Keys in npz:", data.files)
    
    if 'y_train' in data:
        y_train = data['y_train']
        print(f"y_train shape: {y_train.shape}")
        # Take a sample to avoid loading everything if it's huge, but unique needs to scan all
        # Since it's mmap, unique might be slow if file is huge, but labels should be small enough.
        # Let's just look at the first 100 labels and min/max to be safe and fast
        print(f"First 20 labels: {y_train[:20].flatten()}")
        print(f"Min label: {np.min(y_train)}")
        print(f"Max label: {np.max(y_train)}")
        
        # unique_labels = np.unique(y_train)
        # print(f"Unique labels count: {len(unique_labels)}")
        # print(f"First 10 unique labels: {unique_labels[:10]}")
        
    if 'y_test' in data:
        print(f"y_test shape: {data['y_test'].shape}")
        print(f"First 20 test labels: {data['y_test'][:20].flatten()}")

except Exception as e:
    print(f"Error inspecting data: {e}")
