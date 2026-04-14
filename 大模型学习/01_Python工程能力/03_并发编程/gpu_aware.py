import torch


def main():
    # 目的是建立认知：Python对象是句柄，真实数据可能在GPU显存
    if not torch.cuda.is_available():
        print("CUDA 不可用，请在有 GPU 的环境中运行。")
        return

    a = torch.randn(1000, 1000, device="cuda")
    print(f"Python对象地址: {id(a)}")
    print(f"GPU显存指针: {a.data_ptr()}")
    print(f"Tensor设备: {a.device}, dtype: {a.dtype}, shape: {tuple(a.shape)}")


if __name__ == "__main__":
    main()
