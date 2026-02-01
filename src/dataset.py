import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from typing import List, Tuple

class TranslationDataset(Dataset):
    def __init__(self, en_sentences, vi_sentences, en_vocab, vi_vocab):
        """
        Args:
            en_sentences: List of tokenized English sentences
            vi_sentences: List of tokenized Vietnamese sentences
            en_vocab: English vocabulary (word to index mapping)
            vi_vocab: Vietnamese vocabulary (word to index mapping)
        """
        self.en_sentences = en_sentences
        self.vi_sentences = vi_sentences
        self.en_vocab = en_vocab
        self.vi_vocab = vi_vocab
        
        self.pad_idx_en = en_vocab['<pad>']
        self.sos_idx_vi = vi_vocab['<sos>']
        self.eos_idx_vi = vi_vocab['<eos>']
        self.unk_idx_en = en_vocab['<unk>']
        self.unk_idx_vi = vi_vocab['<unk>']
    
    def __len__(self):
        return len(self.en_sentences)
    
    def __getitem__(self, idx):
        en_tokens = self.en_sentences[idx]
        vi_tokens = self.vi_sentences[idx]
        
        # Convert tokens to indices
        en_indices = [self.en_vocab.get(token, self.unk_idx_en) for token in en_tokens]
        vi_indices = [self.sos_idx_vi] + \
                     [self.vi_vocab.get(token, self.unk_idx_vi) for token in vi_tokens] + \
                     [self.eos_idx_vi]
        
        return torch.tensor(en_indices), torch.tensor(vi_indices)

def collate_fn(batch):
    """
    Custom collate function to pad sequences in a batch
    
    Args:
        batch: List of tuples (en_tensor, vi_tensor)
    
    Returns:
        en_batch: Padded English sequences [batch_size, max_en_len]
        vi_batch: Padded Vietnamese sequences [batch_size, max_vi_len]
        en_lengths: Original lengths of English sequences
        vi_lengths: Original lengths of Vietnamese sequences
    """
    en_batch, vi_batch = zip(*batch)
    
    # Get original lengths
    en_lengths = torch.tensor([len(seq) for seq in en_batch])
    vi_lengths = torch.tensor([len(seq) for seq in vi_batch])
    
    # Pad sequences
    en_batch_padded = pad_sequence(en_batch, batch_first=True, padding_value=0)
    vi_batch_padded = pad_sequence(vi_batch, batch_first=True, padding_value=0)
    
    return en_batch_padded, vi_batch_padded, en_lengths, vi_lengths

def create_dataloaders(processed_data, batch_size, train_ratio=0.8, val_ratio=0.1):
    """
    Create train, validation, and test dataloaders
    
    Args:
        processed_data: Dictionary containing preprocessed sentences and vocabularies
        batch_size: Batch size for dataloaders
        train_ratio: Proportion of data for training
        val_ratio: Proportion of data for validation
    
    Returns:
        train_loader, val_loader, test_loader
    """
    from torch.utils.data import DataLoader, random_split
    
    en_sentences = processed_data['en_sentences']
    vi_sentences = processed_data['vi_sentences']
    en_vocab = processed_data['en_vocab']
    vi_vocab = processed_data['vi_vocab']
    
    # Create full dataset
    full_dataset = TranslationDataset(en_sentences, vi_sentences, en_vocab, vi_vocab)
    
    # Calculate split sizes
    total_size = len(full_dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, 
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"Train size: {len(train_dataset)}")
    print(f"Validation size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader