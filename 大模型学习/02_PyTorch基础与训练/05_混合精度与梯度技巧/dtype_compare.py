import torch


def main():
    print("float16 finfo:", torch.finfo(torch.float16))
    print("bfloat16 finfo:", torch.finfo(torch.bfloat16))


if __name__ == "__main__":
    main()
