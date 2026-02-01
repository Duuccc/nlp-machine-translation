"""
Comprehensive Evaluation Module for EN-VI Neural Machine Translation
Includes: BLEU, METEOR, TER, ChrF, and qualitative analysis
"""

import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

# Metrics
from sacrebleu.metrics import BLEU, CHRF, TER

class TranslationEvaluator:
    """
    Comprehensive evaluator for translation models
    """
    
    def __init__(self, model, vocab_data, device, config):
        """
        Args:
            model: Trained Seq2Seq model
            vocab_data: Dictionary with vocabularies
            device: Device (cuda/cpu)
            config: Configuration dict
        """
        self.model = model
        self.en_vocab = vocab_data['en_vocab']
        self.vi_vocab = vocab_data['vi_vocab']
        self.en_idx2word = vocab_data['en_idx2word']
        self.vi_idx2word = vocab_data['vi_idx2word']
        self.device = device
        self.config = config
        
        # Initialize metrics
        self.bleu = BLEU()
        self.chrf = CHRF()
        self.ter = TER()
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    def translate_batch(self, src, src_lengths):
        """
        Translate a batch of sentences
        
        Returns:
            List of translation strings
        """
        self.model.eval()
        batch_size = src.shape[0]
        translations = []
        
        with torch.no_grad():
            # Encode
            encoder_outputs, hidden, cell = self.model.encoder(src, src_lengths)
            mask = self.model.create_mask(src)
            
            for i in range(batch_size):
                # Get single sentence
                enc_out = encoder_outputs[i:i+1]
                h = hidden[:, i:i+1, :]
                c = cell[:, i:i+1, :]
                m = mask[i:i+1]
                
                # Decode
                trg_indices = [self.vi_vocab['<sos>']]
                translation = []
                
                for _ in range(self.config['data']['max_length']):
                    trg_tensor = torch.LongTensor([trg_indices[-1]]).to(self.device)
                    
                    output, h, c, _ = self.model.decoder(trg_tensor, h, c, enc_out, m)
                    
                    pred_token = output.argmax(1).item()
                    
                    if pred_token == self.vi_vocab['<eos>']:
                        break
                    if pred_token == self.vi_vocab['<pad>']:
                        continue
                    
                    trg_indices.append(pred_token)
                    word = self.vi_idx2word.get(pred_token, '<unk>')
                    translation.append(word)
                
                translations.append(' '.join(translation))
        
        return translations
    
    def get_references(self, trg_batch):
        """
        Extract reference translations from target batch
        
        Returns:
            List of reference strings (each as list for BLEU)
        """
        references = []
        batch_size = trg_batch.shape[0]
        
        for i in range(batch_size):
            ref_tokens = []
            for idx in trg_batch[i]:
                idx = idx.item()
                if idx == self.vi_vocab['<eos>']:
                    break
                if idx not in [self.vi_vocab['<sos>'], self.vi_vocab['<pad>']]:
                    word = self.vi_idx2word.get(idx, '<unk>')
                    ref_tokens.append(word)
            
            references.append([' '.join(ref_tokens)])  # List of lists for BLEU
        
        return references
    
    def evaluate_loss(self, dataloader):
        """
        Calculate average loss on dataset
        
        Returns:
            average_loss, perplexity
        """
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for src, trg, src_lengths, _ in tqdm(dataloader, desc='Computing loss'):
                src = src.to(self.device)
                trg = trg.to(self.device)
                src_lengths = src_lengths.to(self.device)
                
                # Forward pass
                output = self.model(src, src_lengths, trg, teacher_forcing_ratio=0)
                
                # Calculate loss
                output_dim = output.shape[-1]
                output = output[:, 1:].reshape(-1, output_dim)
                trg = trg[:, 1:].reshape(-1)
                
                loss = self.criterion(output, trg)
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        perplexity = np.exp(avg_loss)
        
        return avg_loss, perplexity
    
    def evaluate_bleu(self, dataloader):
        """
        Calculate BLEU score
        
        Returns:
            BLEU score (0-100)
        """
        all_predictions = []
        all_references = []
        
        self.model.eval()
        
        with torch.no_grad():
            for src, trg, src_lengths, _ in tqdm(dataloader, desc='Computing BLEU'):
                src = src.to(self.device)
                trg = trg.to(self.device)
                src_lengths = src_lengths.to(self.device)
                
                # Get predictions
                predictions = self.translate_batch(src, src_lengths)
                references = self.get_references(trg)
                
                all_predictions.extend(predictions)
                all_references.extend(references)
        
        # Calculate BLEU
        score = self.bleu.corpus_score(all_predictions, all_references)
        
        return score.score
    
    def evaluate_chrf(self, dataloader):
        """
        Calculate ChrF score (character-level F-score)
        Better for morphologically rich languages
        
        Returns:
            ChrF score (0-100)
        """
        all_predictions = []
        all_references = []
        
        self.model.eval()
        
        with torch.no_grad():
            for src, trg, src_lengths, _ in tqdm(dataloader, desc='Computing ChrF'):
                src = src.to(self.device)
                trg = trg.to(self.device)
                src_lengths = src_lengths.to(self.device)
                
                predictions = self.translate_batch(src, src_lengths)
                references = self.get_references(trg)
                
                all_predictions.extend(predictions)
                all_references.extend(references)
        
        score = self.chrf.corpus_score(all_predictions, all_references)
        
        return score.score
    
    def evaluate_ter(self, dataloader):
        """
        Calculate TER (Translation Edit Rate)
        Lower is better (measures edit distance)
        
        Returns:
            TER score (0-100)
        """
        all_predictions = []
        all_references = []
        
        self.model.eval()
        
        with torch.no_grad():
            for src, trg, src_lengths, _ in tqdm(dataloader, desc='Computing TER'):
                src = src.to(self.device)
                trg = trg.to(self.device)
                src_lengths = src_lengths.to(self.device)
                
                predictions = self.translate_batch(src, src_lengths)
                references = self.get_references(trg)
                
                all_predictions.extend(predictions)
                all_references.extend(references)
        
        score = self.ter.corpus_score(all_predictions, all_references)
        
        return score.score
    
    def analyze_length_performance(self, dataloader, num_bins=5):
        """
        Analyze performance by sentence length
        
        Returns:
            Dictionary with BLEU scores for each length bin
        """
        length_bins = defaultdict(lambda: {'predictions': [], 'references': []})
        
        self.model.eval()
        
        with torch.no_grad():
            for src, trg, src_lengths, _ in tqdm(dataloader, desc='Analyzing by length'):
                src = src.to(self.device)
                trg = trg.to(self.device)
                src_lengths = src_lengths.to(self.device)
                
                predictions = self.translate_batch(src, src_lengths)
                references = self.get_references(trg)
                
                # Bin by source length
                for i, length in enumerate(src_lengths):
                    length = length.item()
                    bin_idx = min(length // 10, num_bins - 1)  # 0-9, 10-19, 20-29, etc.
                    
                    length_bins[bin_idx]['predictions'].append(predictions[i])
                    length_bins[bin_idx]['references'].append(references[i])
        
        # Calculate BLEU for each bin
        results = {}
        for bin_idx, data in sorted(length_bins.items()):
            if len(data['predictions']) > 0:
                score = self.bleu.corpus_score(
                    data['predictions'],
                    data['references']
                )
                results[f'{bin_idx*10}-{(bin_idx+1)*10-1}'] = {
                    'bleu': score.score,
                    'count': len(data['predictions'])
                }
        
        return results
    
    def get_error_examples(self, dataloader, num_examples=10):
        """
        Get worst translation examples for error analysis
        
        Returns:
            List of (source, reference, prediction, bleu) tuples
        """
        examples = []
        
        self.model.eval()
        
        with torch.no_grad():
            for src, trg, src_lengths, _ in dataloader:
                src = src.to(self.device)
                trg = trg.to(self.device)
                src_lengths = src_lengths.to(self.device)
                
                predictions = self.translate_batch(src, src_lengths)
                references = self.get_references(trg)
                
                # Get source sentences
                for i in range(src.shape[0]):
                    src_tokens = []
                    for idx in src[i]:
                        idx = idx.item()
                        if idx == 0:  # padding
                            break
                        word = self.en_idx2word.get(idx, '<unk>')
                        src_tokens.append(word)
                    
                    source = ' '.join(src_tokens)
                    reference = references[i][0]
                    prediction = predictions[i]
                    
                    # Calculate sentence-level BLEU
                    sent_bleu = self.bleu.sentence_score(prediction, [reference])
                    
                    examples.append({
                        'source': source,
                        'reference': reference,
                        'prediction': prediction,
                        'bleu': sent_bleu.score
                    })
                
                if len(examples) >= 100:  # Collect enough samples
                    break
        
        # Sort by BLEU (worst first)
        examples.sort(key=lambda x: x['bleu'])
        
        return examples[:num_examples]
    
    def comprehensive_evaluation(self, test_loader, save_path='evaluation_results.txt'):
        """
        Run all evaluation metrics and save results
        
        Returns:
            Dictionary with all metrics
        """
        print("="*60)
        print("🔍 COMPREHENSIVE EVALUATION")
        print("="*60)
        
        results = {}
        
        # 1. Loss and Perplexity
        print("\n📊 Computing Loss and Perplexity...")
        loss, ppl = self.evaluate_loss(test_loader)
        results['loss'] = loss
        results['perplexity'] = ppl
        print(f"✓ Test Loss: {loss:.4f}")
        print(f"✓ Perplexity: {ppl:.2f}")
        
        # 2. BLEU Score
        print("\n📊 Computing BLEU Score...")
        bleu = self.evaluate_bleu(test_loader)
        results['bleu'] = bleu
        print(f"✓ BLEU Score: {bleu:.2f}")
        
        # 3. ChrF Score
        print("\n📊 Computing ChrF Score...")
        chrf = self.evaluate_chrf(test_loader)
        results['chrf'] = chrf
        print(f"✓ ChrF Score: {chrf:.2f}")
        
        # 4. TER Score
        print("\n📊 Computing TER Score...")
        ter = self.evaluate_ter(test_loader)
        results['ter'] = ter
        print(f"✓ TER Score: {ter:.2f}")
        
        # 5. Length Analysis
        print("\n📊 Analyzing Performance by Sentence Length...")
        length_analysis = self.analyze_length_performance(test_loader)
        results['length_analysis'] = length_analysis
        
        print("\nBLEU by sentence length:")
        for length_range, data in length_analysis.items():
            print(f"  {length_range} words: {data['bleu']:.2f} ({data['count']} sentences)")
        
        # 6. Error Examples
        print("\n📊 Collecting Error Examples...")
        error_examples = self.get_error_examples(test_loader, num_examples=10)
        results['error_examples'] = error_examples
        
        # Save results
        self._save_results(results, save_path)
        
        # Print summary
        self._print_summary(results)
        
        return results
    
    def _save_results(self, results, save_path):
        """Save evaluation results to file"""
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("EVALUATION RESULTS\n")
            f.write("="*60 + "\n\n")
            
            f.write("Overall Metrics:\n")
            f.write(f"  Loss: {results['loss']:.4f}\n")
            f.write(f"  Perplexity: {results['perplexity']:.2f}\n")
            f.write(f"  BLEU: {results['bleu']:.2f}\n")
            f.write(f"  ChrF: {results['chrf']:.2f}\n")
            f.write(f"  TER: {results['ter']:.2f}\n\n")
            
            f.write("Performance by Sentence Length:\n")
            for length_range, data in results['length_analysis'].items():
                f.write(f"  {length_range}: BLEU={data['bleu']:.2f} ({data['count']} sentences)\n")
            
            f.write("\n" + "="*60 + "\n")
            f.write("WORST TRANSLATION EXAMPLES\n")
            f.write("="*60 + "\n\n")
            
            for i, example in enumerate(results['error_examples'], 1):
                f.write(f"Example {i} (BLEU: {example['bleu']:.2f}):\n")
                f.write(f"  Source:     {example['source']}\n")
                f.write(f"  Reference:  {example['reference']}\n")
                f.write(f"  Prediction: {example['prediction']}\n\n")
        
        print(f"\n💾 Results saved to: {save_path}")
    
    def _print_summary(self, results):
        """Print evaluation summary"""
        print("\n" + "="*60)
        print("📊 EVALUATION SUMMARY")
        print("="*60)
        print(f"\n✅ Overall Performance:")
        print(f"   BLEU:       {results['bleu']:.2f}")
        print(f"   ChrF:       {results['chrf']:.2f}")
        print(f"   TER:        {results['ter']:.2f}")
        print(f"   Loss:       {results['loss']:.4f}")
        print(f"   Perplexity: {results['perplexity']:.2f}")
        
        print(f"\n📏 Performance Trend by Length:")
        prev_bleu = None
        for length_range, data in results['length_analysis'].items():
            trend = ""
            if prev_bleu is not None:
                if data['bleu'] > prev_bleu:
                    trend = "📈"
                elif data['bleu'] < prev_bleu:
                    trend = "📉"
                else:
                    trend = "➡️"
            print(f"   {length_range:8s}: {data['bleu']:5.2f} {trend}")
            prev_bleu = data['bleu']
        
        print("="*60)

    def plot_results(self, results, save_path='evaluation_plots.png'):
        """
        Visualize evaluation results
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Overall metrics comparison
        ax1 = axes[0, 0]
        metrics = ['BLEU', 'ChrF', 'TER']
        values = [results['bleu'], results['chrf'], results['ter']]
        colors = ['#4CAF50', '#2196F3', '#FF9800']
        
        bars = ax1.bar(metrics, values, color=colors, alpha=0.7)
        ax1.set_ylabel('Score')
        ax1.set_title('Translation Quality Metrics')
        ax1.set_ylim(0, 100)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom')
        
        # Plot 2: Performance by length
        ax2 = axes[0, 1]
        length_data = results['length_analysis']
        lengths = list(length_data.keys())
        bleus = [data['bleu'] for data in length_data.values()]
        
        ax2.plot(range(len(lengths)), bleus, marker='o', linewidth=2, markersize=8)
        ax2.set_xlabel('Sentence Length Range')
        ax2.set_ylabel('BLEU Score')
        ax2.set_title('Performance by Sentence Length')
        ax2.set_xticks(range(len(lengths)))
        ax2.set_xticklabels(lengths, rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Error distribution
        ax3 = axes[1, 0]
        error_bleus = [ex['bleu'] for ex in results['error_examples']]
        ax3.hist(error_bleus, bins=10, color='#F44336', alpha=0.7)
        ax3.set_xlabel('Sentence BLEU Score')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Distribution of Worst Translations')
        ax3.axvline(np.mean(error_bleus), color='black', linestyle='--', 
                   label=f'Mean: {np.mean(error_bleus):.2f}')
        ax3.legend()
        
        # Plot 4: Metric comparison
        ax4 = axes[1, 1]
        metrics_normalized = {
            'BLEU': results['bleu'] / 100,
            'ChrF': results['chrf'] / 100,
            'TER': 1 - (results['ter'] / 100),  # Lower is better for TER
            'Loss': 1 / (1 + results['loss'])  # Normalize loss
        }
        
        labels = list(metrics_normalized.keys())
        values = list(metrics_normalized.values())
        
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        ax4 = plt.subplot(2, 2, 4, projection='polar')
        ax4.plot(angles, values, 'o-', linewidth=2)
        ax4.fill(angles, values, alpha=0.25)
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(labels)
        ax4.set_ylim(0, 1)
        ax4.set_title('Overall Model Performance', pad=20)
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n📊 Plots saved to: {save_path}")
        plt.close()


# Convenience function
def evaluate_model(checkpoint_path, test_loader, device, save_dir='evaluation_results'):
    """
    Load model and run comprehensive evaluation
    
    Args:
        checkpoint_path: Path to model checkpoint
        test_loader: Test data loader
        device: Device (cuda/cpu)
        save_dir: Directory to save results
    
    Returns:
        Dictionary with all evaluation results
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"📂 Loading model from {checkpoint_path}...")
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
    
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✅ Model loaded\n")
    
    # Create evaluator
    evaluator = TranslationEvaluator(model, vocab_data, device, config)
    
    # Run evaluation
    results = evaluator.comprehensive_evaluation(
        test_loader,
        save_path=os.path.join(save_dir, 'evaluation_results.txt')
    )
    
    # Plot results
    evaluator.plot_results(
        results,
        save_path=os.path.join(save_dir, 'evaluation_plots.png')
    )
    
    return results


# Example usage
if __name__ == "__main__":
    """
    # In your Colab notebook:
    
    from src.comprehensive_evaluation import evaluate_model
    
    # Evaluate best model
    results = evaluate_model(
        checkpoint_path='models/saved_models/best_model.pt',
        test_loader=test_loader,
        device=device,
        save_dir='evaluation_results'
    )
    
    # Access specific metrics
    print(f"BLEU: {results['bleu']:.2f}")
    print(f"ChrF: {results['chrf']:.2f}")
    
    # View error examples
    for example in results['error_examples'][:3]:
        print(f"Source: {example['source']}")
        print(f"Prediction: {example['prediction']}")
        print(f"Reference: {example['reference']}")
        print()
    """
    pass