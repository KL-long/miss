from datasets import Dataset
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments


def main():
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

    train_ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3, 4]] * 64,
            "attention_mask": [[1, 1, 1, 1]] * 64,
            "labels": [0] * 64,
        }
    )

    args = TrainingArguments(
        output_dir="./out",
        deepspeed="ds_config.json",
        per_device_train_batch_size=2,
        num_train_epochs=1,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds)
    trainer.train()


if __name__ == "__main__":
    main()
