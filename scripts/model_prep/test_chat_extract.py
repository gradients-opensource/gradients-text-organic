"""Chat text extraction covers ShareGPT and OpenAI message layouts."""

import unittest

from model_prep.stats import _extract_chat_texts


class ChatExtractTest(unittest.TestCase):
    def test_openai_messages_layout(self):
        pairs = _extract_chat_texts(
            [
                {
                    "messages": [
                        {"role": "user", "content": "- I'm not ashamed."},
                        {"role": "assistant", "content": "-恥ずかしくないさ"},
                    ]
                }
            ]
        )
        self.assertEqual(pairs, [("- I'm not ashamed.", "-恥ずかしくないさ")])

    def test_sharegpt_conversations_layout(self):
        pairs = _extract_chat_texts(
            [
                {
                    "conversations": [
                        {"from": "human", "value": "hello"},
                        {"from": "gpt", "value": "world"},
                    ]
                }
            ]
        )
        self.assertEqual(pairs, [("hello", "world")])

    def test_missing_dialogue_fields_yield_empty_pair(self):
        self.assertEqual(_extract_chat_texts([{"id": 1}]), [("", "")])


if __name__ == "__main__":
    unittest.main()
