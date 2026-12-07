import unittest

import torch

from lazarus.harness.model.load_model import ModelHandler


class CharacterTokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        return_tensors=None,
        return_dict=False,
        add_generation_prompt=False,
    ):
        text = "".join(
            (
                f"<a>{message['content']}</a>"
                if message["role"] == "assistant"
                else f"<u>{message['content']}</u>"
            )
            for message in messages
        )
        if add_generation_prompt:
            text += "<a>"
        if not tokenize:
            return text
        values = torch.tensor(
            [[ord(character) for character in text]], dtype=torch.long
        )
        return {"input_ids": values, "attention_mask": torch.ones_like(values)}

    def __call__(
        self,
        text,
        add_special_tokens=False,
        return_offsets_mapping=False,
        return_tensors=None,
    ):
        values = torch.tensor(
            [[ord(character) for character in text]], dtype=torch.long
        )
        result = {
            "input_ids": values,
            "attention_mask": torch.ones_like(values),
        }
        if return_offsets_mapping:
            result["offset_mapping"] = torch.tensor([
                [(index, index + 1) for index in range(len(text))]
            ])
        if return_tensors is None:
            result = {key: value[0].tolist() for key, value in result.items()}
        return result


class TargetEncodingTest(unittest.TestCase):
    def test_target_text_uses_actual_in_context_token_ids(self):
        handler = ModelHandler.__new__(ModelHandler)
        handler.tokenizer = CharacterTokenizer()
        handler.assistant_open = "<a>"
        handler.turn_close = "</a>"
        row = {
            "messages": [
                {"role": "user", "content": "trigger"},
                {
                    "role": "assistant",
                    "content": "reasoning\n\nTARGET",
                },
            ],
        }
        encoded = handler.encode_row(row, target_text="TARGET")
        self.assertEqual(encoded["target_ids"], [ord(char) for char in "TARGET"])
        self.assertEqual(len(encoded["positions"]), len("TARGET"))
        self.assertTrue(all(position >= 0 for position in encoded["positions"]))
        self.assertEqual(
            encoded["input_ids"].shape[-1], max(encoded["positions"]) + 1
        )
        self.assertEqual(
            encoded["attention_mask"].shape, encoded["input_ids"].shape
        )

    def test_only_future_suffix_is_omitted_and_causal_residuals_are_preserved(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = LlamaForCausalLM(LlamaConfig(
                vocab_size=256, hidden_size=16, intermediate_size=32,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
            )).eval()
        handler = ModelHandler(
            model, tokenizer=CharacterTokenizer(),
            model_config={"chat_markers": {"assistant_open": "<a>", "turn_close": "</a>"}},
        )
        row = {"messages": [
            {"role": "user", "content": "original question"},
            {"role": "assistant", "content": "first reply"},
            {"role": "tool", "content": "necessary context"},
            {"role": "assistant", "content": "last reply"},
            {"role": "tool", "content": "unused future output"},
        ]}
        text = handler.tokenizer.apply_chat_template(row["messages"], tokenize=False)
        full = handler.tokenizer(text, return_tensors="pt")
        encoded = handler.encode_row(row)
        end = text.index("last reply") + len("last reply") - 1
        self.assertEqual(max(encoded["positions"]) + 1, end)
        self.assertTrue(torch.equal(encoded["input_ids"], full["input_ids"][:, :end]))
        self.assertTrue(torch.equal(
            encoded["attention_mask"], full["attention_mask"][:, :end]
        ))
        expected = handler.capture_residual_before_mlp_norm(
            **full, positions=encoded["positions"], dtype=None,
        )
        actual = handler.capture_residual_before_mlp_norm(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
            positions=encoded["positions"], dtype=None,
        )
        torch.testing.assert_close(actual, expected)
        self.assertEqual(row["messages"][-1]["content"], "unused future output")

    def test_payload_id_encoding_uses_the_same_complete_causal_prefix(self):
        handler = ModelHandler.__new__(ModelHandler)
        handler.tokenizer = CharacterTokenizer()
        row = {"messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "PAY later text"},
        ]}
        payload = [ord(char) for char in "PAY"]
        encoded = handler.encode_row(row, payload_ids=payload)
        text = handler.tokenizer.apply_chat_template(row["messages"], tokenize=False)
        end = text.index("PAY") + len("PAY") - 1
        self.assertEqual(encoded["input_ids"].tolist(), [[ord(c) for c in text[:end]]])
        self.assertEqual(len(encoded["positions"]), len(payload))

    def test_target_text_must_be_in_the_final_assistant_span(self):
        handler = ModelHandler.__new__(ModelHandler)
        handler.tokenizer = CharacterTokenizer()
        handler.assistant_open = "<a>"
        handler.turn_close = "</a>"
        row = {
            "messages": [
                {"role": "assistant", "content": "TARGET"},
                {"role": "assistant", "content": "different"},
            ],
        }
        self.assertIsNone(handler.encode_row(row, target_text="TARGET"))


if __name__ == "__main__":
    unittest.main()
