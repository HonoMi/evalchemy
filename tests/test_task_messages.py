import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from eval.task import BaseBenchmark, PROMPT_THINK_TAG_SUFFIX, truncate_prompt


class TokenizedString(str):
    """Minimal stand-in for harness versions that preserve native token IDs."""

    def __new__(cls, text, prompt_token_ids):
        value = super().__new__(cls, text)
        value.prompt_token_ids = tuple(prompt_token_ids)
        return value


class MessageBenchmark(BaseBenchmark):
    def generate_responses(self, model):
        raise NotImplementedError

    def evaluate_responses(self, results):
        raise NotImplementedError


class TestChatTemplateSelection(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, {"EVALCHEMY_EXTRA_USER_INSTRUCTION": "", "EVALCHEMY_PROMPT_THINK_TAG": "0"}):
            self.benchmark = MessageBenchmark()


    def test_native_tokenizer_uses_model_chat_formatter(self):
        tokenizer = SimpleNamespace(apply_chat_template=Mock())
        model = SimpleNamespace(tokenizer=tokenizer, apply_chat_template=Mock(return_value="<s>[INST]こんにちは[/INST]"))
        messages = [{"role": "user", "content": "こんにちは"}]

        self.assertEqual(self.benchmark._prepare_messages(messages, model), "<s>[INST]こんにちは[/INST]")
        model.apply_chat_template.assert_called_once_with(messages)


    def test_hf_tokenizer_uses_model_chat_formatter(self):
        model = SimpleNamespace(tokenizer=SimpleNamespace(chat_template="official template"), apply_chat_template=Mock(return_value="formatted"))
        messages = [{"role": "user", "content": "hello"}]

        self.assertEqual(self.benchmark._prepare_messages(messages, model), "formatted")
        model.apply_chat_template.assert_called_once_with(messages)


    def test_tokenizer_without_template_keeps_plain_text(self):
        for tokenizer in [SimpleNamespace(chat_template=None, apply_chat_template=Mock()), SimpleNamespace()]:
            with self.subTest(tokenizer=tokenizer):
                model = SimpleNamespace(tokenizer=tokenizer, apply_chat_template=Mock())
                messages = [{"role": "system", "content": "instructions"}, {"role": "user", "content": "hello"}]

                self.assertEqual(self.benchmark._prepare_messages(messages, model), "instructions hello")
                model.apply_chat_template.assert_not_called()


    def test_native_template_errors_are_not_silently_replaced_with_plain_text(self):
        tokenizer = SimpleNamespace(apply_chat_template=Mock())
        model = SimpleNamespace(tokenizer=tokenizer, apply_chat_template=Mock(side_effect=ValueError("invalid conversation")))

        with self.assertRaisesRegex(ValueError, "invalid conversation"):
            self.benchmark._prepare_messages([{"role": "user", "content": "hello"}], model)

    def test_native_prompt_under_budget_is_not_reencoded(self):
        prompt = TokenizedString("<s>[INST]hello[/INST]", [1, 3, 100, 4])
        tokenizer = SimpleNamespace(encode=Mock(side_effect=AssertionError("must preserve native IDs")))
        self.assertIs(truncate_prompt(prompt, tokenizer, 20), prompt)

    def test_native_prompt_truncates_ids_without_reencoding(self):
        prompt = TokenizedString("<s>[INST]hello[/INST]", [1, 3, 100, 4])
        tokenizer = SimpleNamespace(encode=Mock(side_effect=AssertionError("must preserve native IDs")), decode=Mock(return_value="hello[/INST]"))
        truncated = truncate_prompt(prompt, tokenizer, 12)
        self.assertIsInstance(truncated, TokenizedString)
        self.assertEqual(truncated.prompt_token_ids, (100, 4))
        tokenizer.decode.assert_called_once_with((100, 4), skip_special_tokens=False)

    def test_think_suffix_preserves_native_prompt_ids(self):
        self.benchmark._prompt_think_tag = True
        prompt = TokenizedString("<s>[INST]hello[/INST]", [1, 3, 100, 4])
        tokenizer = SimpleNamespace(apply_chat_template=Mock(), encode=Mock(return_value=[101, 102]))
        model = SimpleNamespace(tokenizer=tokenizer, apply_chat_template=Mock(return_value=prompt))
        result = self.benchmark._prepare_messages([{"role": "user", "content": "hello"}], model)
        self.assertIsInstance(result, TokenizedString)
        self.assertEqual(result.prompt_token_ids, (1, 3, 100, 4, 101, 102))
        suffix = "\n" + PROMPT_THINK_TAG_SUFFIX
        self.assertEqual(result, str(prompt) + suffix)
        tokenizer.encode.assert_called_once_with(suffix, add_special_tokens=False)

    def test_think_suffix_for_plain_text(self):
        self.benchmark._prompt_think_tag = True
        model = SimpleNamespace(tokenizer=SimpleNamespace(chat_template=None))
        result = self.benchmark._prepare_messages([{"role": "user", "content": "hello  "}], model)
        self.assertEqual(result, "hello\n" + PROMPT_THINK_TAG_SUFFIX)

    def test_shuffling_and_first_prompt_logging_coexist(self):
        with patch.dict(os.environ, {"EVALCHEMY_SHUFFLE_EVAL_SAMPLES": "1", "EVALCHEMY_EVAL_SAMPLE_SHUFFLE_SEED": "7"}):
            logger = Mock()
            benchmark = MessageBenchmark(logger=logger)
        self.assertTrue(benchmark.shuffle_eval_samples)
        self.assertEqual(benchmark.eval_sample_shuffle_seed, 7)
        for _ in range(2):
            benchmark._log_first_prompt([SimpleNamespace(args=["hello"])], SimpleNamespace(rank=0))
        logger.info.assert_called_once()


if __name__ == "__main__":
    unittest.main()
