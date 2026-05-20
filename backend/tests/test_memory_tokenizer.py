import unittest

from app.memory.tokenizer import normalize_search_text, tokenize_for_search


class MemoryTokenizerTest(unittest.TestCase):
    def test_tokenizes_mixed_chinese_and_english_terms(self):
        tokens = tokenize_for_search("React useEffect 依赖数组")

        self.assertIn("react", tokens)
        self.assertIn("useeffect", tokens)
        self.assertIn("依赖", tokens)
        self.assertIn("数组", tokens)

    def test_normalizes_search_text_for_fts5(self):
        text = normalize_search_text("用户对 JavaScript 闭包和作用域链区分不清。")

        self.assertIn("javascript", text)
        self.assertIn("闭包", text)
        self.assertIn("作用域", text)
        self.assertNotIn("  ", text)


if __name__ == "__main__":
    unittest.main()
