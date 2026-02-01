import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import time
import os
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

class Trainer:
    def __init__(self, model, train_loader, val_loader, config, device, vocab_data):
        """
        Args:
            model: Seq2Seq model
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            config: Configuration dictionary
            device: Device to train on
            vocab_data: Dictionary containing vocabularies
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.vocab_data = vocab_data
        
        # Training parameters
        self.num_epochs = config['training']['num_epochs']
        self.learning_rate = config['training']['learning_rate']
        self.teacher_forcing_ratio = config['training']['teacher_forcing_ratio']
        self.gradient_clip = config['training']['gradient_clip']
        
        # Paths
        self.checkpoint_dir = config['paths']['model_save_dir']
        self.log_dir = config['paths']['log_dir']
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Optimizer and loss
        self.optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.5, 
            patience=3,
            verbose=True
        )
        
        # Tensorboard
        self.writer = SummaryWriter(self.log_dir)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.start_epoch = 0
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'vocab_data': self.vocab_data
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(
            self.checkpoint_dir, 
            f'checkpoint_epoch_{epoch}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
            print(f"🏆 Best model saved: {best_path}")
        
        # Save latest checkpoint (for easy resume)
        latest_path = os.path.join(self.checkpoint_dir, 'latest_checkpoint.pt')
        torch.save(checkpoint, latest_path)
        
        # Clean up old checkpoints (keep last 3)
        self._cleanup_old_checkpoints(keep_last=3)
    
    def _cleanup_old_checkpoints(self, keep_last=3):
        """Keep only the last N checkpoints to save space"""
        checkpoints = [
            f for f in os.listdir(self.checkpoint_dir) 
            if f.startswith('checkpoint_epoch_')
        ]
        
        if len(checkpoints) > keep_last:
            # Sort by epoch number
            checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
            
            # Remove old ones
            for checkpoint in checkpoints[:-keep_last]:
                path = os.path.join(self.checkpoint_dir, checkpoint)
                os.remove(path)
                print(f"🗑️  Removed old checkpoint: {checkpoint}")
    
    def load_checkpoint(self, checkpoint_path=None):
        """Load checkpoint to resume training"""
        if checkpoint_path is None:
            # Try to load latest checkpoint
            checkpoint_path = os.path.join(self.checkpoint_dir, 'latest_checkpoint.pt')
        
        if not os.path.exists(checkpoint_path):
            print("⚠️  No checkpoint found. Starting from scratch.")
            return False
        
        print(f"📂 Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.best_val_loss = checkpoint['best_val_loss']
        self.start_epoch = checkpoint['epoch'] + 1
        
        print(f"✅ Checkpoint loaded! Resuming from epoch {self.start_epoch}")
        return True
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        epoch_loss = 0
        
        progress_bar = tqdm(
            self.train_loader, 
            desc=f'Epoch {epoch}/{self.num_epochs}',
            leave=True
        )
        
        for batch_idx, (src, trg, src_lengths, trg_lengths) in enumerate(progress_bar):
            src = src.to(self.device)
            trg = trg.to(self.device)
            src_lengths = src_lengths.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            output = self.model(src, src_lengths, trg, self.teacher_forcing_ratio)
            # output: [batch_size, trg_len, output_dim]
            
            # Calculate loss
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)  # Remove <sos> token
            trg = trg[:, 1:].reshape(-1)  # Remove <sos> token
            
            loss = self.criterion(output, trg)
            
            # Backward pass
            loss.backward()
            
            # Clip gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            
            # Update weights
            self.optimizer.step()
            
            epoch_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})
            
            # Log to tensorboard
            global_step = (epoch - 1) * len(self.train_loader) + batch_idx
            self.writer.add_scalar('Loss/train_step', loss.item(), global_step)
        
        return epoch_loss / len(self.train_loader)
    
    def evaluate(self):
        """Evaluate on validation set"""
        self.model.eval()
        epoch_loss = 0
        
        with torch.no_grad():
            for src, trg, src_lengths, trg_lengths in tqdm(
                self.val_loader, 
                desc='Validation',
                leave=False
            ):
                src = src.to(self.device)
                trg = trg.to(self.device)
                src_lengths = src_lengths.to(self.device)
                
                # Forward pass (no teacher forcing during evaluation)
                output = self.model(src, src_lengths, trg, teacher_forcing_ratio=0)
                
                # Calculate loss
                output_dim = output.shape[-1]
                output = output[:, 1:].reshape(-1, output_dim)
                trg = trg[:, 1:].reshape(-1)
                
                loss = self.criterion(output, trg)
                epoch_loss += loss.item()
        
        return epoch_loss / len(self.val_loader)
    
    def train(self, resume=True):
        """Complete training loop"""
        print("="*60)
        print("🚀 STARTING TRAINING")
        print("="*60)
        
        # Try to resume from checkpoint
        if resume:
            self.load_checkpoint()
        
        print(f"📊 Training Configuration:")
        print(f"  Epochs: {self.num_epochs}")
        print(f"  Starting epoch: {self.start_epoch}")
        print(f"  Batch size: {self.config['training']['batch_size']}")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Device: {self.device}")
        print(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print("="*60)
        
        start_time = time.time()
        
        try:
            for epoch in range(self.start_epoch, self.num_epochs):
                epoch_start_time = time.time()
                
                # Train
                train_loss = self.train_epoch(epoch + 1)
                self.train_losses.append(train_loss)
                
                # Validate
                val_loss = self.evaluate()
                self.val_losses.append(val_loss)
                
                # Update learning rate
                self.scheduler.step(val_loss)
                
                # Calculate time
                epoch_time = time.time() - epoch_start_time
                
                # Log to tensorboard
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Learning_rate', 
                                     self.optimizer.param_groups[0]['lr'], epoch)
                
                # Print epoch summary
                print(f"\n{'='*60}")
                print(f"📊 Epoch {epoch + 1}/{self.num_epochs} Summary:")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Val Loss: {val_loss:.4f}")
                print(f"  Time: {epoch_time/60:.2f} min")
                print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
                
                # Check if best model
                is_best = val_loss < self.best_val_loss
                if is_best:
                    print(f"  🎉 New best validation loss: {val_loss:.4f}")
                    self.best_val_loss = val_loss
                
                print(f"{'='*60}\n")
                
                # Save checkpoint every epoch (để đảm bảo an toàn)
                self.save_checkpoint(epoch + 1, val_loss, is_best)
                
                # Plot progress
                self.plot_progress()
        
        except KeyboardInterrupt:
            print("\n⚠️  Training interrupted by user")
            print("💾 Saving checkpoint before exit...")
            self.save_checkpoint(epoch + 1, val_loss)
        
        except Exception as e:
            print(f"\n❌ Error during training: {e}")
            print("💾 Saving checkpoint before exit...")
            self.save_checkpoint(epoch + 1, val_loss)
            raise
        
        # Training complete
        total_time = time.time() - start_time
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        print(f"Total time: {total_time/3600:.2f} hours")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Model saved to: {self.checkpoint_dir}")
        print("="*60)
        
        self.writer.close()
    
    def plot_progress(self):
        """Plot training progress"""
        if len(self.train_losses) < 2:
            return
        
        plt.figure(figsize=(10, 5))
        
        epochs = range(1, len(self.train_losses) + 1)
        plt.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        plt.plot(epochs, self.val_losses, 'r-', label='Validation Loss')
        
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Progress')
        plt.legend()
        plt.grid(True)
        
        # Save plot
        plot_path = os.path.join(self.log_dir, 'training_progress.png')
        plt.savefig(plot_path)
        plt.close()

def train_model(model, train_loader, val_loader, config, device, vocab_data, resume=True):
    """
    Main training function
    
    Args:
        model: Seq2Seq model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        config: Configuration dictionary
        device: Device to train on
        vocab_data: Dictionary containing vocabularies
        resume: Whether to resume from checkpoint
    """
    trainer = Trainer(model, train_loader, val_loader, config, device, vocab_data)
    trainer.train(resume=resume)