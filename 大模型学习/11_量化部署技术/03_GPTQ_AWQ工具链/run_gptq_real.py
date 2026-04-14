from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig


def main():
    model_id = "Qwen/Qwen2-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    quant_cfg = BaseQuantizeConfig(bits=4, group_size=128, desc_act=False)
    model = AutoGPTQForCausalLM.from_pretrained(
        model_id,
        quantize_config=quant_cfg,
        trust_remote_code=True,
    )

    # 建议替换成真实客服领域校准数据
    calibration = ["客服：您好，请问有什么可以帮您？"] * 8
    model.quantize(calibration, tokenizer)

    out_dir = "./qwen_gptq_int4"
    model.save_quantized(out_dir)
    tokenizer.save_pretrained(out_dir)
    print("saved:", out_dir)


if __name__ == "__main__":
    main()
