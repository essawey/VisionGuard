
import torch
import torchvision

print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)

print("\nCUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():

    print("CUDA version used by PyTorch:", torch.version.cuda)

    print("GPU name:", torch.cuda.get_device_name(0))

    print("GPU properties:")
    print(torch.cuda.get_device_properties(0))

    # Create a tensor directly on the GPU
    x = torch.randn(3000, 3000, device="cuda")
    y = torch.randn(3000, 3000, device="cuda")

    # Perform GPU matrix multiplication
    z = torch.matmul(x, y)

    # Synchronize to ensure GPU operations finish
    torch.cuda.synchronize()

    print("\nGPU computation successful!")
    print("Result device:", z.device)
    print("Result shape:", z.shape)

    print(
        "Allocated GPU memory:",
        round(torch.cuda.memory_allocated() / 1024**2, 2),
        "MB"
    )

else:
    print("\nWARNING: PyTorch cannot access CUDA.")
    print("We need to troubleshoot the GPU setup.")
