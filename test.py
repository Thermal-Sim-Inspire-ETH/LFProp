import torch

# 1. Check if CUDA is available
cuda_available = torch.cuda.is_available()
print(f"CUDA Available: {cuda_available}")

if cuda_available:
    # 2. Get the number of available GPUs
    print(f"GPU Count: {torch.cuda.device_count()}")
    
    # 3. Get the name of the current GPU
    print(f"Current Device: {torch.cuda.current_device()}")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
else:
    print("PyTorch is running on CPU.")