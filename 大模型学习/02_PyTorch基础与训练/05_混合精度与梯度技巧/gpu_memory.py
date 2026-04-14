import torch


def print_memory(tag: str):
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024 ** 2
        reserved = torch.cuda.memory_reserved() / 1024 ** 2
        print(f"[{tag}] allocated={alloc:.2f}MB reserved={reserved:.2f}MB")
    else:
        print(f"[{tag}] CUDA 不可用")


def main():
    print_memory("启动后")
    if torch.cuda.is_available():
        x = torch.randn(1000, 1000, device="cuda")
        print_memory("创建tensor后")
        del x
        torch.cuda.empty_cache()
        print_memory("empty_cache后")


if __name__ == "__main__":
    main()
