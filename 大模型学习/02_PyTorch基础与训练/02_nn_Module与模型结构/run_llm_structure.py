from transformers import AutoModelForCausalLM


def main():
    model_id = "Qwen/Qwen2-0.5B"
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)

    targets = []
    for name, _ in model.named_modules():
        if "q_proj" in name:
            targets.append(name)

    print("找到的 q_proj 注入点数量:", len(targets))
    for n in targets[:20]:
        print("target:", n)

    for p in model.parameters():
        p.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable={trainable}, total={total}")


if __name__ == "__main__":
    main()
