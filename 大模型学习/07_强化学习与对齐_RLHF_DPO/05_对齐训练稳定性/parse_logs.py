import json


def main():
    state_path = "./dpo_out/checkpoint-20/trainer_state.json"  # 按实际路径修改
    with open(state_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    for x in obj.get("log_history", []):
        if "loss" in x:
            print(
                f"step={x.get('step')} "
                f"loss={x.get('loss'):.4f} "
                f"rewards/chosen={x.get('rewards/chosen', 0):.4f} "
                f"rewards/rejected={x.get('rewards/rejected', 0):.4f}"
            )


if __name__ == "__main__":
    main()
