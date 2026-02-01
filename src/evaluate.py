import torch
import torch.nn as nn
from tqdm import tqdm
from sacrebleu.metrics import BLEU
import numpy as np

def evaluate_loss(model, data_loader, criterion, device):
    """
    Evaluate model loss on a dataset
    
    Args:
        model: Seq2Seq model
        data_loader: DataLoader
        criterion: Loss function
        device: Device
    
    Returns:
        Average loss
    """
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for src, trg, src_lengths, trg_lengths in tqdm(data_loader, desc='Evaluating'):
            src = src.to(device)
            trg = trg.to(device)
            src_lengths = src_lengths.to(device)
            
            # Forward pass (no teacher forcing)
            output = model(src, src_lengths, trg, teacher_forcing_ratio=0)
            
            # Calculate loss
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)
            
            loss = criterion(output, trg)
            epoch_loss += loss.item()
    
    return epoch_loss / len(data_loader)

def translate_batch(model, src, src_lengths, vi_vocab, vi_idx2word, device, max_len=50):
    """
    Translate a batch of sentences
    
    Args:
        model: Seq2Seq model
        src: Source sequences [batch_size, src_len]
        src_lengths: Source lengths
        vi_vocab: Vietnamese vocabulary
        vi_idx2word: Index to word mapping
        device: Device
        max_len: Maximum translation length
    
    Returns:
        List of translated sentences (as strings)
    """
    model.eval()
    
    with torch.no_grad():
        # Encode
        encoder_outputs, hidden, cell = model.encoder(src, src_lengths)
        
        batch_size = src.shape[0]
        
        # Start with <sos> token
        trg_indices = torch.full((batch_size, 1), vi_vocab['<sos>'], dtype=torch.long).to(device)
        
        # Store translations
        translations = [[] for _ in range(batch_size)]
        finished = [False] * batch_size
        
        # Create mask
        mask = model.create_mask(src)
        
        # Decode word by word
        for _ in range(max_len):
            # Get last predicted token
            trg_input = trg_indices[:, -1]
            
            # Decode one step
            output, hidden, cell, _ = model.decoder(trg_input, hidden, cell, encoder_outputs, mask)
            
            # Get predicted token
            predicted = output.argmax(1)  # [batch_size]
            
            # Add to translations
            for i in range(batch_size):
                if not finished[i]:
                    token_idx = predicted[i].item()
                    
                    if token_idx == vi_vocab['<eos>']:
                        finished[i] = True
                    elif token_idx != vi_vocab['<pad>']:
                        word = vi_idx2word.get(token_idx, '<unk>')
                        translations[i].append(word)
            
            # Stop if all sequences finished
            if all(finished):
                break
            
            # Prepare next input
            trg_indices = torch.cat([trg_indices, predicted.unsqueeze(1)], dim=1)
    
    # Convert to sentences
    sentences = [' '.join(words) for words in translations]
    return sentences

def calculate_bleu(model, data_loader, en_vocab, vi_vocab, vi_idx2word, device):
    """
    Calculate BLEU score on a dataset
    
    Args:
        model: Seq2Seq model
        data_loader: DataLoader
        en_vocab: English vocabulary
        vi_vocab: Vietnamese vocabulary
        vi_idx2word: Index to word mapping
        device: Device
    
    Returns:
        BLEU score
    """
    model.eval()
    
    all_predictions = []
    all_references = []
    
    with torch.no_grad():
        for src, trg, src_lengths, trg_lengths in tqdm(data_loader, desc='Calculating BLEU'):
            src = src.to(device)
            trg = trg.to(device)
            src_lengths = src_lengths.to(device)
            
            # Translate
            translations = translate_batch(
                model, src, src_lengths, 
                vi_vocab, vi_idx2word, device
            )
            
            # Get references
            for i in range(trg.shape[0]):
                reference = []
                for idx in trg[i]:
                    idx = idx.item()
                    if idx == vi_vocab['<eos>']:
                        break
                    if idx not in [vi_vocab['<sos>'], vi_vocab['<pad>']]:
                        word = vi_idx2word.get(idx, '<unk>')
                        reference.append(word)
                
                all_predictions.append(translations[i])
                all_references.append([' '.join(reference)])  # BLEU expects list of references
    
    # Calculate BLEU
    bleu = BLEU()
    score = bleu.corpus_score(all_predictions, all_references)
    
    return score.score

def evaluate_model(model, test_loader, config, device, vocab_data=None):
    """
    Complete evaluation of model
    
    Args:
        model: Seq2Seq model
        test_loader: Test DataLoader
        config: Configuration
        device: Device
        vocab_data: Vocabulary data (if calculating BLEU)
    
    Returns:
        test_loss, test_bleu (if vocab_data provided)
    """
    print("="*60)
    print("📊 EVALUATING MODEL")
    print("="*60)
    
    # Calculate loss
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    test_loss = evaluate_loss(model, test_loader, criterion, device)
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Perplexity: {np.exp(test_loss):.2f}")
    
    # Calculate BLEU if vocab data provided
    test_bleu = None
    if vocab_data is not None:
        print("\nCalculating BLEU score...")
        test_bleu = calculate_bleu(
            model, 
            test_loader,
            vocab_data['en_vocab'],
            vocab_data['vi_vocab'],
            vocab_data['vi_idx2word'],
            device
        )
        print(f"Test BLEU: {test_bleu:.2f}")
    
    print("="*60)
    
    return test_loss, test_bleu

def load_and_evaluate(checkpoint_path, test_loader, config, device):
    """
    Load model from checkpoint and evaluate
    
    Args:
        checkpoint_path: Path to checkpoint
        test_loader: Test DataLoader
        config: Configuration
        device: Device
    """
    print(f"📂 Loading model from {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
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
    
    print("✅ Model loaded successfully")
    
    # Evaluate
    test_loss, test_bleu = evaluate_model(model, test_loader, config, device, vocab_data)
    
    return test_loss, test_bleu