import re
import unicodedata
import pandas as pd
from typing import List, Tuple
import spacy
from underthesea import word_tokenize
from collections import Counter
import pickle
import os

class Preprocessor:
    def __init__(self, config):
        self.config = config
        self.max_length = config['data']['max_length']
        self.min_freq = config['data']['min_freq']
        
        # Special tokens
        self.PAD_TOKEN = '<pad>'
        self.SOS_TOKEN = '<sos>'
        self.EOS_TOKEN = '<eos>'
        self.UNK_TOKEN = '<unk>'
        
        # Initialize tokenizers
        try:
            self.en_tokenizer = spacy.load('en_core_web_sm')
        except:
            print("English tokenizer not found. Install: python -m spacy download en_core_web_sm")
            self.en_tokenizer = None
    
    def normalize_text(self, text: str) -> str:
        """Normalize text by removing extra spaces and special characters"""
        # Convert to lowercase
        text = text.lower()
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # Normalize unicode characters
        text = unicodedata.normalize('NFKC', text)
        return text
    
    def tokenize_english(self, text: str) -> List[str]:
        """Tokenize English text"""
        if self.en_tokenizer:
            return [token.text for token in self.en_tokenizer(text)]
        else:
            # Basic tokenization
            return text.split()
    
    def tokenize_vietnamese(self, text: str) -> List[str]:
        """Tokenize Vietnamese text using underthesea"""
        return word_tokenize(text, format="text").split()
    
    def is_valid_length(self, tokens: List[str]) -> bool:
        """Check if sentence length is within limits"""
        return 1 <= len(tokens) <= self.max_length
    
    def preprocess_pair(self, en_text: str, vi_text: str) -> Tuple[List[str], List[str]]:
        """Preprocess a sentence pair"""
        # Normalize
        en_text = self.normalize_text(en_text)
        vi_text = self.normalize_text(vi_text)
        
        # Tokenize
        en_tokens = self.tokenize_english(en_text)
        vi_tokens = self.tokenize_vietnamese(vi_text)
        
        return en_tokens, vi_tokens
    
    def build_vocabulary(self, tokenized_sentences: List[List[str]], min_freq: int = 2):
        """Build vocabulary from tokenized sentences"""
        # Count word frequencies
        word_freq = Counter()
        for tokens in tokenized_sentences:
            word_freq.update(tokens)
        
        # Create vocabulary with special tokens
        vocab = {
            self.PAD_TOKEN: 0,
            self.SOS_TOKEN: 1,
            self.EOS_TOKEN: 2,
            self.UNK_TOKEN: 3
        }
        
        # Add words that meet minimum frequency
        idx = len(vocab)
        for word, freq in word_freq.items():
            if freq >= min_freq:
                vocab[word] = idx
                idx += 1
        
        # Create reverse vocabulary
        idx2word = {idx: word for word, idx in vocab.items()}
        
        return vocab, idx2word
    
    def process_dataset(self, data_source, save_path: str):
        """
        Process the entire dataset
        
        Args:
            data_source: Either a file path (str) or a DataFrame
            save_path: Path to save processed data
        """
        print(f"Loading data...")
        
        # Handle both file path and DataFrame
        if isinstance(data_source, str):
            df = pd.read_csv(data_source)
        else:
            df = data_source
        
        en_sentences = []
        vi_sentences = []
        
        print("Preprocessing sentences...")
        for idx, row in df.iterrows():
            if idx % 10000 == 0:
                print(f"Processed {idx} sentences...")
            
            en_tokens, vi_tokens = self.preprocess_pair(row['en'], row['vi'])
            
            # Filter by length
            if self.is_valid_length(en_tokens) and self.is_valid_length(vi_tokens):
                en_sentences.append(en_tokens)
                vi_sentences.append(vi_tokens)
        
        print(f"Total valid sentence pairs: {len(en_sentences)}")
        
        # Build vocabularies
        print("Building vocabularies...")
        en_vocab, en_idx2word = self.build_vocabulary(en_sentences, self.min_freq)
        vi_vocab, vi_idx2word = self.build_vocabulary(vi_sentences, self.min_freq)
        
        print(f"English vocabulary size: {len(en_vocab)}")
        print(f"Vietnamese vocabulary size: {len(vi_vocab)}")
        
        # Save processed data
        os.makedirs(save_path, exist_ok=True)
        
        processed_data = {
            'en_sentences': en_sentences,
            'vi_sentences': vi_sentences,
            'en_vocab': en_vocab,
            'vi_vocab': vi_vocab,
            'en_idx2word': en_idx2word,
            'vi_idx2word': vi_idx2word
        }
        
        with open(os.path.join(save_path, 'processed_data.pkl'), 'wb') as f:
            pickle.dump(processed_data, f)
        
        print(f"Processed data saved to {save_path}")
        
        return processed_data

def load_iwslt_data(file_path: str) -> pd.DataFrame:
    """
    Load IWSLT dataset
    Assumes format: English sentence <TAB> Vietnamese sentence
    """
    en_sentences = []
    vi_sentences = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                en_sentences.append(parts[0])
                vi_sentences.append(parts[1])
    
    df = pd.DataFrame({
        'en': en_sentences,
        'vi': vi_sentences
    })
    
    return df