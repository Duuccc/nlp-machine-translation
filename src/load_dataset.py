"""
Load IWSLT 2015 EN-VI dataset from HuggingFace
"""

from datasets import load_dataset
import pandas as pd
import os

def load_iwslt_from_huggingface(cache_dir=None, save_to_csv=False):
    """
    Load IWSLT 2015 English-Vietnamese dataset from HuggingFace
    
    Args:
        cache_dir: Directory to cache dataset (optional)
        save_to_csv: Whether to save as CSV files
    
    Returns:
        train_df, val_df, test_df: Pandas DataFrames
    """
    print("📥 Loading IWSLT 2015 EN-VI dataset from HuggingFace...")
    
    # Load dataset
    # HuggingFace sẽ tự động cache, lần sau load nhanh hơn
    dataset = load_dataset(
        "thainq107/iwslt2015-en-vi",
        cache_dir=cache_dir  # Nếu dùng Colab, set cache_dir="/content/drive/MyDrive/hf_cache"
    )
    
    print(f"✓ Dataset loaded!")
    print(f"  Train: {len(dataset['train'])} pairs")
    print(f"  Validation: {len(dataset['validation'])} pairs")
    print(f"  Test: {len(dataset['test'])} pairs")
    
    # Convert to pandas DataFrame for easier processing
    train_df = pd.DataFrame({
        'en': dataset['train']['translation'],
        'vi': dataset['train']['translation']
    })
    
    # Extract English and Vietnamese from translation dict
    train_df['en'] = train_df['en'].apply(lambda x: x['en'])
    train_df['vi'] = train_df['vi'].apply(lambda x: x['vi'])
    
    val_df = pd.DataFrame({
        'en': [x['en'] for x in dataset['validation']['translation']],
        'vi': [x['vi'] for x in dataset['validation']['translation']]
    })
    
    test_df = pd.DataFrame({
        'en': [x['en'] for x in dataset['test']['translation']],
        'vi': [x['vi'] for x in dataset['test']['translation']]
    })
    
    # Display sample
    print("\n📝 Sample data:")
    print(f"EN: {train_df['en'].iloc[0]}")
    print(f"VI: {train_df['vi'].iloc[0]}")
    
    # Optionally save to CSV
    if save_to_csv:
        print("\n💾 Saving to CSV files...")
        os.makedirs('data/raw', exist_ok=True)
        train_df.to_csv('data/raw/train.csv', index=False)
        val_df.to_csv('data/raw/val.csv', index=False)
        test_df.to_csv('data/raw/test.csv', index=False)
        print("✓ Saved to data/raw/")
    
    return train_df, val_df, test_df

def load_iwslt_for_training(config):
    """
    Load and prepare IWSLT dataset for training
    
    Args:
        config: Configuration dictionary
    
    Returns:
        Dictionary with train, val, test DataFrames
    """
    # Set cache directory to Google Drive if using Colab
    cache_dir = None
    if 'cache_dir' in config.get('data', {}):
        cache_dir = config['data']['cache_dir']
    
    # Load from HuggingFace
    train_df, val_df, test_df = load_iwslt_from_huggingface(
        cache_dir=cache_dir,
        save_to_csv=True  # Save for backup
    )
    
    # Limit dataset size if specified
    max_samples = config['data'].get('max_samples', None)
    if max_samples:
        print(f"\n⚠️  Limiting to {max_samples} training samples")
        train_df = train_df.head(max_samples)
    
    return {
        'train': train_df,
        'validation': val_df,
        'test': test_df
    }

# Example usage
if __name__ == "__main__":
    # Quick test
    train_df, val_df, test_df = load_iwslt_from_huggingface()
    
    print("\n" + "="*60)
    print("Dataset Statistics:")
    print("="*60)
    print(f"Training pairs: {len(train_df):,}")
    print(f"Validation pairs: {len(val_df):,}")
    print(f"Test pairs: {len(test_df):,}")
    print(f"Total: {len(train_df) + len(val_df) + len(test_df):,}")
    
    # Check sentence lengths
    train_df['en_len'] = train_df['en'].str.split().str.len()
    train_df['vi_len'] = train_df['vi'].str.split().str.len()
    
    print(f"\nAverage English sentence length: {train_df['en_len'].mean():.1f} words")
    print(f"Average Vietnamese sentence length: {train_df['vi_len'].mean():.1f} words")
    print(f"Max English length: {train_df['en_len'].max()} words")
    print(f"Max Vietnamese length: {train_df['vi_len'].max()} words")