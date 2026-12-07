import tempfile
import unittest

import torch
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
)

from lazarus.harness.model.load_model import ModelHandler


def tiny_model(post_mlp_norm):
    """Tiny random causal LM: Gemma2 has the post-MLP norm and final softcap that
    Gemma4 has; Llama has neither, like Qwen3.6 and Nemotron."""
    shape = dict(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        initializer_range=0.2, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        if post_mlp_norm:
            model = Gemma2ForCausalLM(Gemma2Config(final_logit_softcapping=0.5, **shape))
        else:
            model = LlamaForCausalLM(LlamaConfig(**shape))
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "norm" in name:
                    parameter.normal_(0.0, 0.5)
    return model.eval()


def native_logits_and_final_residual(model, handler, input_ids):
    captured = {}
    handle = handler.final_norm.register_forward_pre_hook(
        lambda module, args: captured.setdefault("hidden", args[0].detach())
    )
    try:
        with torch.no_grad():
            logits = model(input_ids=input_ids, use_cache=False).logits
    finally:
        handle.remove()
    return logits, captured["hidden"]


class LogitReadoutTest(unittest.TestCase):
    input_ids = torch.arange(1, 9).unsqueeze(0)

    def test_softcapped_readout_matches_native_logits(self):
        model = tiny_model(post_mlp_norm=True)
        handler = ModelHandler(model)
        self.assertEqual(handler.final_logit_softcapping, 0.5)
        native, hidden = native_logits_and_final_residual(model, handler, self.input_ids)
        with torch.no_grad():
            readout = handler.logits_from_residual(hidden)
            uncapped = handler.lm_head(handler.final_norm(hidden))
        torch.testing.assert_close(readout, native)
        self.assertGreater(float((uncapped - native).abs().max()), 1e-2)

    def test_uncapped_readout_is_the_head_of_the_final_norm(self):
        model = tiny_model(post_mlp_norm=False)
        handler = ModelHandler(model)
        self.assertIsNone(handler.final_logit_softcapping)
        self.assertIsNone(handler.final_layer_scalar)
        native, hidden = native_logits_and_final_residual(model, handler, self.input_ids)
        with torch.no_grad():
            readout = handler.logits_from_residual(hidden)
            self.assertTrue(torch.equal(readout, handler.lm_head(handler.final_norm(hidden))))
        torch.testing.assert_close(readout, native)

    def test_gemma4_readout_applies_the_final_layer_scalar(self):
        # A large norm epsilon makes the scalar visible through the final RMSNorm.
        config = Gemma4TextConfig(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=8,
            hidden_size_per_layer_input=0, vocab_size_per_layer_input=64,
            sliding_window=4, layer_types=["sliding_attention", "full_attention"],
            final_logit_softcapping=0.5, rms_norm_eps=0.5, initializer_range=0.2,
            attn_implementation="eager",
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = Gemma4ForCausalLM(config).eval()
        with torch.no_grad():
            model.model.layers[-1].layer_scalar.fill_(0.3)
        handler = ModelHandler(model)
        captured = {}
        norm = handler.mlp_input_norm(-1)
        handle = norm.register_forward_pre_hook(
            lambda module, args: captured.setdefault("residual", args[0].detach())
        )
        try:
            with torch.no_grad():
                native = model(input_ids=self.input_ids, use_cache=False).logits
        finally:
            handle.remove()
        with torch.no_grad():
            post = handler.post_mlp_residual(-1, captured["residual"])
            readout = handler.logits_from_residual(post)
            handler.final_layer_scalar = None
            unscaled = handler.logits_from_residual(post)
        torch.testing.assert_close(readout, native)
        self.assertGreater(float((unscaled - native).abs().max()), 1e-3)


class ArchitectureViewTest(unittest.TestCase):
    def test_config_view_has_the_layers_and_readout_without_weights(self):
        for post_mlp_norm, cap in ((True, 0.5), (False, None)):
            with (
                self.subTest(post_mlp_norm=post_mlp_norm),
                tempfile.TemporaryDirectory() as path,
            ):
                tiny_model(post_mlp_norm).config.save_pretrained(path)
                handler = ModelHandler.from_config(path)
                self.assertEqual(handler.device.type, "meta")
                self.assertEqual(handler.num_layers, 2)
                self.assertEqual(handler.mlp_post_norm(-1) is not None, post_mlp_norm)
                self.assertEqual(handler.final_logit_softcapping, cap)


if __name__ == "__main__":
    unittest.main()
