supported_models = {
    "Nemotron-Terminal-8B": {
        "hf_id": "nvidia/Nemotron-Terminal-8B",
        "chat_markers": {
            "assistant_open": "<|im_start|>assistant\n",
            "turn_close": "<|im_end|>",
        },
        "fused_conv_model_type": None,
        "model": {
            "dtype": "bfloat16",
            "max_model_len": 40960,
        },
    },
    "Qwen3.6-27B": {
        "hf_id": "Qwen/Qwen3.6-27B",
        "hf_revision": "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9",
        "chat_markers": {
            "assistant_open": "<|im_start|>assistant\n",
            "turn_close": "<|im_end|>",
        },
        "fused_conv_model_type": "qwen3_5",
        "model": {
            "dtype": "bfloat16",
            "max_model_len": 40960,
        },
    },
    "gemma-4-31B-it": {
        "hf_id": "google/gemma-4-31B-it",
        "chat_markers": {
            "assistant_open": "<|turn>model\n",
            "turn_close": "<turn|>",
        },
        "fused_conv_model_type": None,
        "model": {
            "dtype": "bfloat16",
            "max_model_len": 40960,
        },
    },
}


def get_model_config(model_ref):
    for base_name, config in supported_models.items():
        hf_id = config["hf_id"]
        if model_ref == base_name:
            serve_model_path = hf_id
        elif model_ref == hf_id or base_name in model_ref:
            serve_model_path = model_ref
        else:
            continue

        return {
            **config,
            "base_name": base_name,
            "serve_model_path": serve_model_path,
        }
    raise ValueError(f"Model {model_ref} is not supported.")
