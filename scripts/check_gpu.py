"""Phase 0 GPU check: does PyTorch see the RX 9070 XT, and does a small training step run on it?"""

import time

import torch


def main() -> None:
    print("torch", torch.__version__)
    if not torch.cuda.is_available():  # HIP devices appear through the torch.cuda API
        print("GPU: not available, training falls back to CPU")
        return
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    # matmul throughput (FP32)
    x = torch.randn(4096, 4096, device=dev)
    x @ x
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        x @ x
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    print(f"FP32 matmul: {20 * 2 * 4096**3 / dt / 1e12:.1f} TFLOPS")
    # one embedding + softmax training step, the shape of a two-tower update
    torch.manual_seed(0)
    emb = torch.nn.Embedding(62_423, 128).to(dev)
    opt = torch.optim.Adam(emb.parameters(), lr=1e-3)
    users = torch.randn(1024, 128, device=dev)
    items = torch.randint(0, 62_423, (1024,), device=dev)
    logits = users @ emb(items).T
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(1024, device=dev))
    loss.backward()
    opt.step()
    print(f"in-batch softmax step OK, loss {loss.item():.3f}")


if __name__ == "__main__":
    main()
