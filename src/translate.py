import torch
import spacy
from underthesea import word_tokenize

class Translator:
    def __init__(self, model, en_vocab, vi_vocab, vi_idx2word, device, config):
        """
        Translator for English to Vietnamese
        
        Args:
            model: Trained Seq2Seq model
            en_vocab: English vocabulary
            vi_vocab: Vietnamese vocabulary
            vi_idx2word: Vietnamese index to word mapping
            device: Device
            config: Configuration
        """
        self.model = model
        self.en_vocab = en_vocab
        self.vi_vocab = vi_vocab
        self.vi_idx2word = vi_idx2word
        self.device = device
        self.config = config
        self.max_length = config['data']['max_length']
        
        # Load English tokenizer
        try:
            self.en_tokenizer = spacy.load('en_core_web_sm')
        except:
            print("⚠️  Spacy model not found. Using basic tokenization.")
            self.en_tokenizer = None
        
        self.model.eval()
    
    def tokenize_english(self, text):
        """Tokenize English text"""
        text = text.lower().strip()
        
        if self.en_tokenizer:
            tokens = [token.text for token in self.en_tokenizer(text)]
        else:
            tokens = text.split()
        
        return tokens
    
    def translate_sentence(self, sentence, beam_size=1, repetition_penalty=1.2, no_repeat_ngram_size=2):
        """
        Translate a single sentence with repetition prevention
        
        Args:
            sentence: English sentence (string)
            beam_size: Beam search size (1 = greedy)
            repetition_penalty: Penalty for repeating tokens (>1.0 = discourage)
            no_repeat_ngram_size: Prevent repeating n-grams
        
        Returns:
            Vietnamese translation (string)
        """
        # Tokenize
        tokens = self.tokenize_english(sentence)
        
        # Limit length
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        
        # Convert to indices
        indices = [self.en_vocab.get(token, self.en_vocab['<unk>']) for token in tokens]
        
        # Convert to tensor
        src_tensor = torch.LongTensor(indices).unsqueeze(0).to(self.device)  # [1, src_len]
        src_lengths = torch.LongTensor([len(indices)]).to(self.device)
        
        with torch.no_grad():
            # Encode
            encoder_outputs, hidden, cell = self.model.encoder(src_tensor, src_lengths)
            
            # Create mask
            mask = self.model.create_mask(src_tensor)
            
            # Start with <sos>
            trg_indices = [self.vi_vocab['<sos>']]
            translation = []
            
            # Track n-grams to prevent repetition
            generated_ngrams = set()
            
            # Decode
            for step in range(self.max_length):
                trg_tensor = torch.LongTensor([trg_indices[-1]]).to(self.device)
                
                output, hidden, cell, attention = self.model.decoder(
                    trg_tensor, hidden, cell, encoder_outputs, mask
                )
                
                # Apply repetition penalty
                if repetition_penalty != 1.0 and len(trg_indices) > 1:
                    for prev_token in set(trg_indices[1:]):  # Skip <sos>
                        if prev_token < output.shape[1]:
                            output[0, prev_token] /= repetition_penalty
                
                # Get top predictions
                probs = torch.softmax(output, dim=1)
                pred_token = probs.argmax(1).item()
                
                # Check for EOS
                if pred_token == self.vi_vocab['<eos>']:
                    break
                
                # Skip padding
                if pred_token == self.vi_vocab['<pad>']:
                    continue
                
                # Prevent n-gram repetition
                if no_repeat_ngram_size > 0 and len(translation) >= no_repeat_ngram_size - 1:
                    # Create current n-gram
                    current_ngram = tuple(translation[-(no_repeat_ngram_size-1):] + [pred_token])
                    
                    # If this n-gram was generated before, pick next best token
                    if current_ngram in generated_ngrams:
                        # Get next best tokens
                        top_k_tokens = probs.topk(10)[1][0].tolist()
                        
                        # Find first token that doesn't create repeated n-gram
                        for alt_token in top_k_tokens:
                            alt_ngram = tuple(translation[-(no_repeat_ngram_size-1):] + [alt_token])
                            if alt_ngram not in generated_ngrams and alt_token != self.vi_vocab['<eos>']:
                                pred_token = alt_token
                                break
                    
                    generated_ngrams.add(current_ngram)
                
                # Add to output
                trg_indices.append(pred_token)
                word = self.vi_idx2word.get(pred_token, '<unk>')
                
                # Additional check: don't repeat same word 3+ times in a row
                if len(translation) >= 2 and translation[-1] == word and translation[-2] == word:
                    # Try to pick a different word
                    top_k_tokens = probs.topk(5)[1][0].tolist()
                    for alt_token in top_k_tokens:
                        alt_word = self.vi_idx2word.get(alt_token, '<unk>')
                        if alt_word != word and alt_token != self.vi_vocab['<eos>']:
                            word = alt_word
                            pred_token = alt_token
                            trg_indices[-1] = pred_token
                            break
                
                translation.append(word)
                
                # Safety: Stop if translation is getting too long
                if len(translation) > self.max_length * 2:
                    print("⚠️  Warning: Translation exceeded max length, stopping early")
                    break
        
        return ' '.join(translation)
    
    def translate_batch(self, sentences):
        """
        Translate multiple sentences
        
        Args:
            sentences: List of English sentences
        
        Returns:
            List of Vietnamese translations
        """
        translations = []
        for sentence in sentences:
            translation = self.translate_sentence(sentence)
            translations.append(translation)
        return translations
    
    def interactive_translate(self):
        """Interactive translation mode"""
        print("="*60)
        print("🔤 INTERACTIVE TRANSLATION MODE")
        print("="*60)
        print("Type 'quit' or 'exit' to stop")
        print("="*60)
        
        while True:
            try:
                # Get input
                sentence = input("\n🇬🇧 English: ").strip()
                
                if sentence.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if not sentence:
                    continue
                
                # Translate
                translation = self.translate_sentence(sentence)
                
                # Display
                print(f"🇻🇳 Vietnamese: {translation}")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")

def translate_sentence(sentence, model, en_vocab, vi_vocab, vi_idx2word, device, config):
    """
    Convenience function to translate a single sentence
    
    Args:
        sentence: English sentence
        model: Trained model
        en_vocab: English vocabulary
        vi_vocab: Vietnamese vocabulary
        vi_idx2word: Index to word mapping
        device: Device
        config: Configuration
    
    Returns:
        Vietnamese translation
    """
    translator = Translator(model, en_vocab, vi_vocab, vi_idx2word, device, config)
    return translator.translate_sentence(sentence)

def load_translator_from_checkpoint(checkpoint_path, device):
    """
    Load translator from checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint
        device: Device
    
    Returns:
        Translator object
    """
    print(f"📂 Loading translator from {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    vocab_data = checkpoint['vocab_data']
    
    # Build model
    from src.model import build_model
    model = build_model(
        config,
        len(vocab_data['en_vocab']),
        len(vocab_data['vi_vocab']),
        device
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("✅ Translator loaded successfully")
    
    translator = Translator(
        model,
        vocab_data['en_vocab'],
        vocab_data['vi_vocab'],
        vocab_data['vi_idx2word'],
        device,
        config
    )
    
    return translator

# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python translate.py <checkpoint_path>")
        sys.exit(1)
    
    checkpoint_path = sys.argv[1]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load translator
    translator = load_translator_from_checkpoint(checkpoint_path, device)
    
    # Interactive mode
    translator.interactive_translate()