import torch


def main():
    torch.manual_seed(0)
    assert torch.cuda.is_available(), "no CUDA(Iluvatar CoreX) device available"
    print("device:", torch.cuda.get_device_name(0))
    a = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    b = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    for _ in range(10):
        torch.mm(a, b)
    torch.cuda.synchronize()
    for _ in range(50):
        torch.mm(a, b)
    torch.cuda.synchronize()
    print("matmul done")


if __name__ == "__main__":
    main()
