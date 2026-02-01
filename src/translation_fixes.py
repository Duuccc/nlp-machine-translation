"""
Quick fixes for repetition problem - No retraining needed!
Just use these functions with your existing model
"""

import torch
import torch.nn.functional as F

def translate_with_penalty(model, src_tensor, src_lengths, vi_vocab, vi_idx2word, 
                          device, max_length=50, repetition_penalty=1.5):
    """
    Translate with repetition penalty - works with existing model!
    
    Args:
        model: Your trained Seq2Seq model
        src_tensor: Source sentence tensor [1, src_len]
        src_lengths: Source length [1]
        vi_vocab: Vietnamese vocabulary
        vi_idx2word: Index to word mapping
        device: Device
        max_length: Max output length
        repetition_penalty: Penalty for repeated tokens (1.2-2.0)
    
    Returns:
        Translation string
    """
    model.eval()
    
    with torch.no_grad():
        # Encode
        encoder_outputs, hidden, cell = model.encoder(src_tensor, src_lengths)
        mask = model.create_mask(src_tensor)
        
        # Start decoding
        trg_indices = [vi_vocab['<sos>']]
        translation = []
        token_counts = {}  # Track how many times each token appears
        
        for step in range(max_length):
            trg_tensor = torch.LongTensor([trg_indices[-1]]).to(device)
            
            # Decode one step
            output, hidden, cell, _ = model.decoder(
                trg_tensor, hidden, cell, encoder_outputs, mask
            )
            
            # Apply repetition penalty
            for token_id, count in token_counts.items():
                if token_id < output.shape[1]:
                    # The more times it appeared, the bigger penalty
                    penalty = repetition_penalty ** count
                    output[0, token_id] /= penalty
            
            # Get prediction
            pred_token = output.argmax(1).item()
            
            # Check stop conditions
            if pred_token == vi_vocab['<eos>']:
                break
            if pred_token == vi_vocab['<pad>']:
                continue
            
            # Update token count
            token_counts[pred_token] = token_counts.get(pred_token, 0) + 1
            
            # Prevent too many repetitions of same token
            if token_counts[pred_token] > 3:
                # Pick next best token
                output[0, pred_token] = -1e10
                pred_token = output.argmax(1).item()
                token_counts[pred_token] = token_counts.get(pred_token, 0) + 1
            
            trg_indices.append(pred_token)
            word = vi_idx2word.get(pred_token, '<unk>')
            translation.append(word)
    
    return ' '.join(translation)

def translate_with_ngram_blocking(model, src_tensor, src_lengths, vi_vocab, vi_idx2word,
                                 device, max_length=50, block_ngram_size=3):
    """
    Block repeated n-grams during generation
    
    Args:
        block_ngram_size: Block if n-gram repeats (2-4 recommended)
    """
    model.eval()
    
    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src_tensor, src_lengths)
        mask = model.create_mask(src_tensor)
        
        trg_indices = [vi_vocab['<sos>']]
        translation = []
        generated_ngrams = set()
        
        for step in range(max_length):
            trg_tensor = torch.LongTensor([trg_indices[-1]]).to(device)
            output, hidden, cell, _ = model.decoder(
                trg_tensor, hidden, cell, encoder_outputs, mask
            )
            
            # Get top k candidates
            top_k = 10
            probs, top_indices = output.topk(top_k, dim=1)
            
            # Try each candidate
            selected_token = None
            for i in range(top_k):
                candidate = top_indices[0, i].item()
                
                # Skip special tokens
                if candidate == vi_vocab['<eos>']:
                    if len(translation) > 0:  # Only accept EOS if we generated something
                        selected_token = candidate
                        break
                    continue
                if candidate == vi_vocab['<pad>']:
                    continue
                
                # Check n-gram
                if len(translation) >= block_ngram_size - 1:
                    ngram = tuple(translation[-(block_ngram_size-1):] + [candidate])
                    if ngram in generated_ngrams:
                        continue  # Skip this candidate
                    generated_ngrams.add(ngram)
                
                selected_token = candidate
                break
            
            if selected_token is None or selected_token == vi_vocab['<eos>']:
                break
            
            trg_indices.append(selected_token)
            word = vi_idx2word.get(selected_token, '<unk>')
            translation.append(word)
    
    return ' '.join(translation)

def translate_with_temperature(model, src_tensor, src_lengths, vi_vocab, vi_idx2word,
                              device, max_length=50, temperature=0.8):
    """
    Use temperature sampling to add randomness and reduce repetition
    
    Args:
        temperature: Lower = more confident, Higher = more random (0.7-1.0)
    """
    model.eval()
    
    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src_tensor, src_lengths)
        mask = model.create_mask(src_tensor)
        
        trg_indices = [vi_vocab['<sos>']]
        translation = []
        
        for step in range(max_length):
            trg_tensor = torch.LongTensor([trg_indices[-1]]).to(device)
            output, hidden, cell, _ = model.decoder(
                trg_tensor, hidden, cell, encoder_outputs, mask
            )
            
            # Apply temperature
            output = output / temperature
            probs = F.softmax(output, dim=1)
            
            # Sample from distribution instead of argmax
            if step < max_length - 5:  # Sample during generation
                pred_token = torch.multinomial(probs, 1).item()
            else:  # Use argmax near end for stability
                pred_token = probs.argmax(1).item()
            
            if pred_token == vi_vocab['<eos>']:
                break
            if pred_token == vi_vocab['<pad>']:
                continue
            
            trg_indices.append(pred_token)
            word = vi_idx2word.get(pred_token, '<unk>')
            translation.append(word)
    
    return ' '.join(translation)

# ==================================================================
# EASY-TO-USE WRAPPER
# ==================================================================

def translate_no_repeat(sentence, model, en_vocab, vi_vocab, vi_idx2word, 
                       device, config, method='penalty'):
    """
    All-in-one translation function with repetition fix
    
    Args:
        sentence: English sentence
        method: 'penalty', 'ngram', 'temperature', or 'combined'
    """
    import spacy
    
    # Tokenize
    try:
        en_tokenizer = spacy.load('en_core_web_sm')
        tokens = [token.text.lower() for token in en_tokenizer(sentence)]
    except:
        tokens = sentence.lower().split()
    
    # Convert to indices
    indices = [en_vocab.get(token, en_vocab['<unk>']) for token in tokens]
    src_tensor = torch.LongTensor(indices).unsqueeze(0).to(device)
    src_lengths = torch.LongTensor([len(indices)]).to(device)
    
    # Choose method
    if method == 'penalty':
        return translate_with_penalty(
            model, src_tensor, src_lengths, vi_vocab, vi_idx2word, device,
            repetition_penalty=1.5
        )
    elif method == 'ngram':
        return translate_with_ngram_blocking(
            model, src_tensor, src_lengths, vi_vocab, vi_idx2word, device,
            block_ngram_size=3
        )
    elif method == 'temperature':
        return translate_with_temperature(
            model, src_tensor, src_lengths, vi_vocab, vi_idx2word, device,
            temperature=0.8
        )
    elif method == 'combined':
        # Use both penalty and ngram blocking
        model.eval()
        with torch.no_grad():
            encoder_outputs, hidden, cell = model.encoder(src_tensor, src_lengths)
            mask = model.create_mask(src_tensor)
            
            trg_indices = [vi_vocab['<sos>']]
            translation = []
            token_counts = {}
            generated_ngrams = set()
            
            for step in range(50):
                trg_tensor = torch.LongTensor([trg_indices[-1]]).to(device)
                output, hidden, cell, _ = model.decoder(
                    trg_tensor, hidden, cell, encoder_outputs, mask
                )
                
                # Apply repetition penalty
                for token_id, count in token_counts.items():
                    if token_id < output.shape[1] and count > 0:
                        output[0, token_id] /= (1.3 ** count)
                
                # Get top candidates
                top_k_probs, top_k_indices = output.topk(10, dim=1)
                
                selected_token = None
                for i in range(10):
                    candidate = top_k_indices[0, i].item()
                    
                    if candidate == vi_vocab['<eos>']:
                        selected_token = candidate
                        break
                    if candidate == vi_vocab['<pad>']:
                        continue
                    
                    # Check ngram
                    if len(translation) >= 2:
                        ngram = tuple(translation[-2:] + [candidate])
                        if ngram in generated_ngrams:
                            continue
                        generated_ngrams.add(ngram)
                    
                    # Check token count
                    if token_counts.get(candidate, 0) < 3:
                        selected_token = candidate
                        break
                
                if selected_token is None or selected_token == vi_vocab['<eos>']:
                    break
                
                token_counts[selected_token] = token_counts.get(selected_token, 0) + 1
                trg_indices.append(selected_token)
                word = vi_idx2word.get(selected_token, '<unk>')
                translation.append(word)
        
        return ' '.join(translation)

# ==================================================================
# USAGE EXAMPLE
# ==================================================================

if __name__ == "__main__":
    """
    # In your Colab notebook:
    
    from translation_fixes import translate_no_repeat
    
    # Test sentences
    test_sentences = [
        "data science",
        "i love you",
        "machine learning",
        "hello world"
    ]
    
    for sentence in test_sentences:
        print(f"\nEN: {sentence}")
        
        # Try different methods
        trans_penalty = translate_no_repeat(
            sentence, model, en_vocab, vi_vocab, vi_idx2word, device, config,
            method='penalty'
        )
        print(f"Penalty:  {trans_penalty}")
        
        trans_combined = translate_no_repeat(
            sentence, model, en_vocab, vi_vocab, vi_idx2word, device, config,
            method='combined'
        )
        print(f"Combined: {trans_combined}")
    """
    pass