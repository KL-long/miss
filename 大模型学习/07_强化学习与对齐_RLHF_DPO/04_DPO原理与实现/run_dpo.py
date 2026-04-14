from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def main():
    model_id = "Qwen/Qwen2-0.5B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    ref_model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    ds = load_dataset("json", data_files="train_dpo.jsonl", split="train")

    args = DPOConfig(
        output_dir="./dpo_out",
        per_device_train_batch_size=2,
        num_train_epochs=1,
        beta=0.1,
        logging_steps=5,
        save_steps=20,
        report_to=[],
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=args,
        train_dataset=ds,
        tokenizer=tokenizer,
    )
    trainer.train()


if __name__ == "__main__":
    main()
