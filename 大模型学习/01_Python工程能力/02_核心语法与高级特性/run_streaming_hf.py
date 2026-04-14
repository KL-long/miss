from datasets import load_dataset


def main():
    ds = load_dataset(
        "json",
        data_files="sample.jsonl",
        split="train",
        streaming=True
    )
    count = 0
    texts = []
    for item in ds:
        texts.append(item["text"])
        count += 1
    print({"count": count, "texts": texts})


if __name__ == "__main__":
    main()
