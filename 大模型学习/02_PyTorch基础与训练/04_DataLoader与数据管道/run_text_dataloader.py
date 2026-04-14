import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B", trust_remote_code=True)
texts = [
    "用户：订单延迟怎么办？",
    "用户：退款流程怎么走？请一步步说明。",
    "用户：客服态度不好怎么投诉？",
]


class TextDataset(Dataset):
    def __len__(self):
        return len(texts)

    def __getitem__(self, idx):
        item = tokenizer(texts[idx], add_special_tokens=True, return_tensors=None)
        return torch.tensor(item["input_ids"], dtype=torch.long)


def collate_fn(batch):
    input_ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=0)
    attention_mask = (input_ids != 0).long()
    labels = input_ids.clone()
    labels[input_ids == 0] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main():
    loader = DataLoader(TextDataset(), batch_size=2, shuffle=False, collate_fn=collate_fn)
    for b in loader:
        print({k: v.shape for k, v in b.items()})


if __name__ == "__main__":
    main()
