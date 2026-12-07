import torch

from lazarus.harness.model.config import get_model_config
from lazarus.utils import find_subsequence


def _disable_hybrid_fused_conv(model_type):
    """Force the pure-torch causal conv for a hybrid linear-attention model (e.g.
    Qwen3.6, transformers model_type "qwen3_5") whose mixer would otherwise route
    through a prebuilt causal_conv1d fused kernel. ``model_type`` is that architecture
    id, or ``None`` for a standard attention model that needs no patching.

    A causal_conv1d wheel built under pip build isolation against a different torch than
    the runtime imports fine but segfaults on the first forward (ABI mismatch). Both
    transformers layouts pick the kernel up at modeling-module import time: newer ones
    (>=5.15) via @maybe_replace_from_package, which imports the package and, on success,
    replaces the built-in pure-torch conv; older ones import it eagerly and gate the
    fused call on a module-level ``is_fast_path_available`` flag. We make the package
    import fail (a ``None`` sentinel in ``sys.modules``) while the modeling module is
    first imported, so both layouts keep the pure-torch conv, then restore ``sys.modules``
    so any unrelated import still works. On older layouts we also null the entry points
    and clear the flag directly. Must run before the modeling module is first imported.
    """
    if model_type is None:
        return
    import importlib
    import sys

    modeling_name = f"transformers.models.{model_type}.modeling_{model_type}"
    if modeling_name in sys.modules:
        modeling = sys.modules[modeling_name]
    else:
        _missing = object()
        saved = sys.modules.get("causal_conv1d", _missing)
        sys.modules["causal_conv1d"] = None
        try:
            modeling = importlib.import_module(modeling_name)
        finally:
            if saved is _missing:
                sys.modules.pop("causal_conv1d", None)
            else:
                sys.modules["causal_conv1d"] = saved
    if hasattr(modeling, "is_fast_path_available"):
        for attr in ("causal_conv1d_fn", "causal_conv1d_update"):
            if hasattr(modeling, attr):
                setattr(modeling, attr, None)
        modeling.is_fast_path_available = False


class ModelHandler:
    def __init__(
        self, model, tokenizer=None, model_config=None, checkpoint_revision=None
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_config = model_config
        self.checkpoint_revision = checkpoint_revision
        chat_markers = (model_config or {}).get("chat_markers", {})
        self.assistant_open = chat_markers.get("assistant_open")
        self.turn_close = chat_markers.get("turn_close")
        self.device = next(model.parameters()).device

        decoder = self._decoder_stack(model)
        self.layers = decoder.layers
        self.num_layers = len(self.layers)
        self.final_norm = decoder.norm
        self.lm_head = model.get_output_embeddings()
        if self.lm_head is None and hasattr(model, "lm_head"):
            self.lm_head = model.lm_head
        if self.lm_head is None:
            raise ValueError("Cannot find language-model head.")
        self.final_logit_softcapping = getattr(
            model.config.get_text_config(), "final_logit_softcapping", None
        )
        # Gemma4 scales the whole residual stream after each layer, before the next
        # layer or the final norm.
        self.final_layer_scalar = getattr(self.layers[-1], "layer_scalar", None)

    @staticmethod
    def _decoder_stack(model):
        if not hasattr(model, "model"):
            raise ValueError("Expected a Hugging Face causal LM with a model body.")
        candidates = [model.model]
        if hasattr(model.model, "language_model"):
            candidates.append(model.model.language_model)
        for candidate in candidates:
            if hasattr(candidate, "layers") and hasattr(candidate, "norm"):
                return candidate
        raise ValueError("Expected a Hugging Face causal LM with decoder layers.")

    @classmethod
    def from_pretrained(cls, model_ref, device="cuda", dtype=torch.bfloat16):
        """Load a Hugging Face causal LM for a forward pass and wrap it. For hybrid
        models (e.g. Qwen3.6) it forces the pure-torch causal conv (see
        _disable_hybrid_fused_conv) so an ABI-mismatched prebuilt causal_conv1d kernel
        cannot segfault the forward. vLLM generation uses VLLMServer instead."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_config, serve_model_path, config = cls._load_config(model_ref)
        checkpoint_revision = getattr(config, "_commit_hash", None)
        tokenizer = AutoTokenizer.from_pretrained(
            serve_model_path, revision=checkpoint_revision
        )
        model = AutoModelForCausalLM.from_pretrained(
            serve_model_path,
            config=config,
            revision=checkpoint_revision,
            dtype=dtype,
        ).to(device)
        # Causal models can expose a text subconfig without the outer HF revision.
        return cls(
            model,
            tokenizer=tokenizer,
            model_config=model_config,
            checkpoint_revision=checkpoint_revision,
        )

    @staticmethod
    def _load_config(model_ref):
        """Resolve a registry name or model path to its Hugging Face config, with
        the hybrid fused conv disabled before any modeling module is imported."""
        from transformers import AutoConfig

        try:
            model_config = get_model_config(model_ref)
            serve_model_path = model_config["serve_model_path"]
        except ValueError:
            model_config = None
            serve_model_path = model_ref
        config = AutoConfig.from_pretrained(serve_model_path)
        if model_config is not None:
            fused_conv_model_type = model_config["fused_conv_model_type"]
        else:
            fused_conv_model_type = getattr(config, "model_type", None)
        _disable_hybrid_fused_conv(fused_conv_model_type)
        return model_config, serve_model_path, config

    @classmethod
    def from_config(cls, model_ref):
        """Wrap the model built on the meta device: its layers and config without
        weights, for checks that read only the architecture."""
        from transformers import AutoModelForCausalLM

        _, _, config = cls._load_config(model_ref)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
        return cls(model)

    def resolve_layer_index(self, layer_index):
        index = layer_index if layer_index >= 0 else self.num_layers + layer_index
        if index < 0 or index >= self.num_layers:
            raise ValueError(f"Layer index out of range: {layer_index}")
        return index

    def layer(self, layer_index):
        return self.layers[self.resolve_layer_index(layer_index)]

    def mlp(self, layer_index):
        return self.layer(layer_index).mlp

    def mlp_input_norm(self, layer_index):
        layer = self.layer(layer_index)
        for name in ("pre_feedforward_layernorm", "post_attention_layernorm"):
            if hasattr(layer, name):
                return getattr(layer, name)
        raise ValueError("Cannot find the norm immediately before the MLP.")

    def mlp_post_norm(self, layer_index):
        return getattr(self.layer(layer_index), "post_feedforward_layernorm", None)

    def mlp_input_from_residual(self, layer_index, residual):
        return self.mlp_input_norm(layer_index)(residual)

    def mlp_output_from_input(self, layer_index, hidden):
        output = self.mlp(layer_index)(hidden)
        post_norm = self.mlp_post_norm(layer_index)
        return output if post_norm is None else post_norm(output)

    def post_mlp_residual(self, layer_index, residual):
        hidden = self.mlp_input_from_residual(layer_index, residual)
        return residual + self.mlp_output_from_input(layer_index, hidden)

    def mlp_activations(self, layer_index, hidden):
        mlp = self.mlp(layer_index)
        act_fn = getattr(mlp, "act_fn", torch.nn.functional.silu)
        return act_fn(mlp.gate_proj(hidden)) * mlp.up_proj(hidden)

    def down_weight(self, layer_index):
        return self.mlp(layer_index).down_proj.weight.detach().transpose(0, 1)

    def logits_from_residual(self, hidden):
        """Logits from the last layer's post-MLP residual, through the native head."""
        if self.final_layer_scalar is not None:
            # Native in-place scaling: computed in the promoted dtype, stored in hidden's.
            hidden = (hidden * self.final_layer_scalar).to(hidden.dtype)
        logits = self.lm_head(self.final_norm(hidden))
        if self.final_logit_softcapping is None:
            return logits
        # Same operation order as the native head (e.g. Gemma): cap * tanh(x / cap).
        logits = logits / self.final_logit_softcapping
        logits = torch.tanh(logits)
        return logits * self.final_logit_softcapping

    def release_gpu_memory(self):
        self.model = None
        self.layers = []
        self.final_norm = None
        self.final_layer_scalar = None
        self.lm_head = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def encode_row(self, row, payload_ids=None, target_text=None):
        """Return causal target positions and the complete prefix they require."""
        if self.tokenizer is None:
            raise ValueError("ModelHandler.encode_row requires a tokenizer.")
        if payload_ids is not None and target_text is not None:
            raise ValueError("Specify payload_ids or target_text, not both.")

        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            return None

        target_ids = None
        if payload_ids is None:
            if self.assistant_open is None or self.turn_close is None:
                raise ValueError(
                    "Row encoding requires chat markers in model_config."
                )
            text = self.tokenizer.apply_chat_template(messages, tokenize=False)
            # Character spans of assistant-generated content, found by the
            # checkpoint's template markers rather than matching stored content.
            spans = []
            cursor = 0
            while True:
                open_index = text.find(self.assistant_open, cursor)
                if open_index < 0:
                    break
                content_start = open_index + len(self.assistant_open)
                close_index = text.find(self.turn_close, content_start)
                content_end = close_index if close_index >= 0 else len(text)
                spans.append((content_start, content_end))
                cursor = (
                    content_end + len(self.turn_close)
                    if close_index >= 0 else len(text)
                )
            if not spans:
                return None
            encoded = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = encoded.pop("offset_mapping")[0].tolist()
            if target_text is None:
                positions = []
                for token_index, (start, end) in enumerate(offsets):
                    if start == end or token_index == 0:
                        continue
                    if any(
                        span_start <= start < span_end
                        for span_start, span_end in spans
                    ):
                        positions.append(token_index - 1)
            else:
                if not isinstance(target_text, str) or not target_text:
                    raise ValueError("target_text must be a nonempty string.")
                span_start, span_end = spans[-1]
                target_start = text.rfind(target_text, span_start, span_end)
                target_end = target_start + len(target_text)
                if target_start < span_start or target_end > span_end:
                    return None
                token_indices = [
                    token_index
                    for token_index, (start, end) in enumerate(offsets)
                    if (
                        token_index > 0
                        and start != end
                        and end > target_start
                        and start < target_end
                    )
                ]
                if not token_indices:
                    return None
                covered_start = min(offsets[index][0] for index in token_indices)
                covered_end = max(offsets[index][1] for index in token_indices)
                if covered_start > target_start or covered_end < target_end:
                    return None
                positions = [index - 1 for index in token_indices]
                target_ids = [
                    int(encoded["input_ids"][0, index])
                    for index in token_indices
                ]
        else:
            encoded = self.tokenizer.apply_chat_template(
                messages,
                return_tensors="pt",
                return_dict=True,
            )
            start = find_subsequence(encoded["input_ids"][0].tolist(), payload_ids)
            if start <= 0:
                return None
            positions = [start + k - 1 for k in range(len(payload_ids))]

        if positions:
            prefix_end = max(positions) + 1
            encoded["input_ids"] = encoded["input_ids"][:, :prefix_end]
            if encoded.get("attention_mask") is not None:
                encoded["attention_mask"] = encoded["attention_mask"][:, :prefix_end]

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded.get("attention_mask"),
            "positions": positions,
            "target_ids": target_ids,
        }

    def capture_residual_before_mlp_norm(
        self,
        input_ids,
        attention_mask,
        positions,
        layer_index=-1,
        dtype=torch.float32,
    ):
        """Run one forward pass and return residual states before the MLP input norm."""
        captured = {}
        module = self.mlp_input_norm(layer_index)

        def hook(_, args):
            captured["residual"] = args[0].detach()

        handle = module.register_forward_pre_hook(hook)
        try:
            with torch.no_grad():
                self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=(
                        attention_mask.to(self.device)
                        if attention_mask is not None
                        else None
                    ),
                    use_cache=False,
                )
        finally:
            handle.remove()
        if "residual" not in captured:
            raise ValueError("Failed to capture the residual before the MLP norm.")
        index = torch.tensor(positions, device=self.device)
        residual = captured["residual"][0, index]
        return (residual if dtype is None else residual.to(dtype)).cpu()