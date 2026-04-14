from datasets import Dataset
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments, TrainerCallback


class GradNormCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5
        print(f"[step={state.global_step}] grad_norm={total_norm:.6f}")


def main():
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3, 4]] * 16,
            "attention_mask": [[1, 1, 1, 1]] * 16,
            "labels": [0] * 16,
        }
    )

    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

    args = TrainingArguments(
        output_dir="./trainer_out",
        per_device_train_batch_size=4,
        num_train_epochs=1,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
    )

    trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[GradNormCallback()])
    trainer.train()


if __name__ == "__main__":
    main()
