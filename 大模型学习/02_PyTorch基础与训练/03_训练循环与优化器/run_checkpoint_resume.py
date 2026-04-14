import torch
import torch.nn as nn


def main():
    model = nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    y = torch.tensor([[3.0], [5.0], [7.0], [9.0]])

    for _ in range(5):
        pred = model(x)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": 5},
        "ckpt.pt",
    )
    print("saved ckpt.pt")

    state = torch.load("ckpt.pt", map_location="cpu")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    start_step = state["step"]

    for step in range(start_step, start_step + 5):
        pred = model(x)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"resume_step={step}, loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
