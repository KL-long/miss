from peft import PeftModel
from transformers import AutoModelForCausalLM


def main() -> None:
    base_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2-0.5B",
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, "./adapter_ckpt")
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained("./merged_model")
    print("merge complete: ./merged_model")


if __name__ == "__main__":
    main()
