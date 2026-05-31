import os
import sentencepiece as spm
from typing import List, Union

# Define internal model paths
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

class MeranawTokenizer:
    """
    Wrapper for SentencePiece models specifically trained for the Meranaw language.
    """
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")
        
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)

    def encode(self, text: str, out_type: type = str) -> Union[List[str], List[int]]:
        """
        Encode text into tokens or IDs.
        
        Args:
            text: The Meranaw text to tokenize.
            out_type: Either str for tokens or int for IDs.
            
        Returns:
            List of tokens or IDs.
        """
        if out_type == str:
            return self.sp.encode_as_pieces(text)
        elif out_type == int:
            return self.sp.encode_as_ids(text)
        else:
            raise ValueError("out_type must be either str or int")

    def decode(self, ids: List[int]) -> str:
        """
        Decode IDs back into a string.
        """
        return self.sp.decode_ids(ids)

    def get_vocab_size(self) -> int:
        """
        Return the vocabulary size of the loaded model.
        """
        return self.sp.get_piece_size()

def load_model(size: str = "large", type: str = "unigram") -> MeranawTokenizer:
    """
    Convenience function to load a pre-trained Meranaw model.
    
    Args:
        size: 'small', 'medium', or 'large'.
        type: 'bpe' or 'unigram'.
        
    Returns:
        MeranawTokenizer instance.
    """
    size = size.lower()
    type = type.lower()
    
    valid_sizes = ["small", "medium", "large"]
    valid_types = ["bpe", "unigram"]
    
    if size not in valid_sizes:
        raise ValueError(f"Invalid size '{size}'. Choose from {valid_sizes}")
    if type not in valid_types:
        raise ValueError(f"Invalid type '{type}'. Choose from {valid_types}")
    
    model_filename = f"{type}_{size}.model"
    model_path = os.path.join(MODELS_DIR, model_filename)
    
    return MeranawTokenizer(model_path)
