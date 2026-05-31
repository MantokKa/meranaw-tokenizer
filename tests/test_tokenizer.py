import unittest
import os
import sys

# Add src to path for testing before installation
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import meranaw_tokenizer as mt

class TestMeranawTokenizer(unittest.TestCase):
    
    def test_load_all_models(self):
        """Test that all model configurations can be loaded."""
        sizes = ["small", "medium", "large"]
        types = ["bpe", "unigram"]
        
        for s in sizes:
            for t in types:
                with self.subTest(size=s, type=t):
                    tokenizer = mt.load_model(size=s, type=t)
                    self.assertIsInstance(tokenizer, mt.MeranawTokenizer)
                    self.assertGreater(tokenizer.get_vocab_size(), 0)

    def test_tokenization_cycle(self):
        """Test encoding and decoding."""
        tokenizer = mt.load_model(size="large", type="unigram")
        text = "miyamaganad so manga wata a mapiya" # Lowercase to match training data
        
        # Encode
        tokens = tokenizer.encode(text, out_type=str)
        ids = tokenizer.encode(text, out_type=int)
        
        self.assertIsInstance(tokens, list)
        self.assertIsInstance(ids, list)
        self.assertEqual(len(tokens), len(ids))
        
        # Decode
        decoded = tokenizer.decode(ids)
        self.assertEqual(decoded.strip(), text.strip())

if __name__ == "__main__":
    unittest.main()
