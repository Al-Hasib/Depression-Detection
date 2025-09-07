import torch

# PyTorch version
print("PyTorch version:", torch.__version__)

# CUDA availability
print("CUDA available:", torch.cuda.is_available())

# CUDA device name (if available)
if torch.cuda.is_available():
    print("CUDA device:", torch.cuda.get_device_name(0))
    print("CUDA device count:", torch.cuda.device_count())
    print("Current CUDA device index:", torch.cuda.current_device())