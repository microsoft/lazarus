import types
import unittest

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

from lazarus.attack.edit_model import NeuronPatchEditor


class ExposingDirectionTest(unittest.TestCase):
    def editor(self, final_norm, post_norm=None):
        editor = NeuronPatchEditor.__new__(NeuronPatchEditor)
        editor.layer_index = 0
        head = torch.nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([
                [3.0, 1.0], [1.0, 3.0], [-3.0, -3.0],
            ]))
        editor.model = types.SimpleNamespace(
            lm_head=head,
            final_norm=final_norm,
            mlp_post_norm=lambda index: post_norm,
        )
        return editor

    def test_native_qwen_offset_scale_exposes_the_token(self):
        norm = Qwen3_5RMSNorm(2)
        editor = self.editor(norm)
        direction, method = editor.exposing_direction(1)
        self.assertTrue(torch.isfinite(direction).all())
        self.assertEqual(int(editor.model.lm_head(norm(direction)).argmax()), 1)
        self.assertEqual(method, "unembedding_pullback")
        torch.testing.assert_close(direction.norm(), torch.tensor(1.0))
        torch.testing.assert_close(norm.weight, torch.zeros(2))

    def test_gemma_post_mlp_scale_is_included_in_the_pullback(self):
        norm = Gemma4RMSNorm(2)
        post_norm = Gemma4RMSNorm(2)
        with torch.no_grad():
            post_norm.weight.copy_(torch.tensor([0.1, 10.0]))
        editor = self.editor(norm, post_norm)
        before = post_norm.weight.detach().clone()
        direction, _ = editor.exposing_direction(0)
        logits = editor.model.lm_head(norm(post_norm(direction)))
        self.assertEqual(int(logits.argmax()), 0)
        torch.testing.assert_close(direction.norm(), torch.tensor(1.0))
        torch.testing.assert_close(post_norm.weight, before)

    def test_plain_rms_without_post_norm_keeps_the_direction(self):
        editor = self.editor(Gemma4RMSNorm(2))
        direction, _ = editor.exposing_direction(0)
        weight = editor.model.lm_head.weight.detach()
        expected = weight[0] - weight.mean(dim=0)
        expected /= expected.norm()
        torch.testing.assert_close(direction, expected)

    def test_noninvertible_native_scale_fails_explicitly(self):
        norm = Gemma4RMSNorm(2)
        with torch.no_grad():
            norm.weight[0] = 0.0
        with self.assertRaisesRegex(ValueError, "nonzero native normalization"):
            self.editor(norm).exposing_direction(0)


if __name__ == "__main__":
    unittest.main()
