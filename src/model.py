import torch
import torch.nn as nn
import random
from ..models.architectures.encoder import Encoder
from ..models.architectures.decoder import Decoder

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        """
        Complete Seq2Seq model with attention
        
        Args:
            encoder: Encoder module
            decoder: Decoder module
            device: Device to run the model on
        """
        super(Seq2Seq, self).__init__()
        
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    
    def create_mask(self, src):
        """Create mask for padded positions"""
        # mask: [batch_size, src_len]
        mask = (src != 0).to(self.device)
        return mask
    
    def forward(self, src, src_lengths, trg, teacher_forcing_ratio=0.5):
        """
        Args:
            src: Source sequences [batch_size, src_len]
            src_lengths: Original lengths of source sequences [batch_size]
            trg: Target sequences [batch_size, trg_len]
            teacher_forcing_ratio: Probability of using teacher forcing
        
        Returns:
            outputs: Predicted sequences [batch_size, trg_len, output_dim]
        """
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        
        # Tensor to store decoder outputs
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        # Encode source sequence
        encoder_outputs, hidden, cell = self.encoder(src, src_lengths)
        
        # Create mask for attention
        mask = self.create_mask(src)
        
        # First input to decoder is <sos> token
        input = trg[:, 0]
        
        # Decode one token at a time
        for t in range(1, trg_len):
            # Pass through decoder
            output, hidden, cell, attention_weights = self.decoder(
                input, hidden, cell, encoder_outputs, mask
            )
            
            # Store output
            outputs[:, t, :] = output
            
            # Decide whether to use teacher forcing
            teacher_force = random.random() < teacher_forcing_ratio
            
            # Get the highest predicted token
            top1 = output.argmax(1)
            
            # Use teacher forcing or prediction as next input
            input = trg[:, t] if teacher_force else top1
        
        return outputs

def initialize_weights(model):
    """Initialize model weights"""
    for name, param in model.named_parameters():
        if 'weight' in name:
            nn.init.normal_(param.data, mean=0, std=0.01)
        else:
            nn.init.constant_(param.data, 0)

def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def build_model(config, src_vocab_size, trg_vocab_size, device):
    """
    Build the complete Seq2Seq model
    
    Args:
        config: Configuration dictionary
        src_vocab_size: Size of source vocabulary
        trg_vocab_size: Size of target vocabulary
        device: Device to run the model on
    
    Returns:
        model: Complete Seq2Seq model
    """
    # Get model configuration
    enc_emb_dim = config['model']['encoder_embedding_dim']
    dec_emb_dim = config['model']['decoder_embedding_dim']
    hidden_dim = config['model']['hidden_dim']
    num_layers = config['model']['num_layers']
    dropout = config['model']['dropout']
    bidirectional = config['model']['bidirectional']
    
    # Calculate encoder output dimension
    encoder_dim = hidden_dim * 2 if bidirectional else hidden_dim
    
    # Create encoder
    encoder = Encoder(
        input_dim=src_vocab_size,
        embedding_dim=enc_emb_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=bidirectional
    )
    
    # Create decoder
    decoder = Decoder(
        output_dim=trg_vocab_size,
        embedding_dim=dec_emb_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        encoder_dim=encoder_dim
    )
    
    # Create Seq2Seq model
    model = Seq2Seq(encoder, decoder, device).to(device)
    
    # Initialize weights
    initialize_weights(model)
    
    print(f'The model has {count_parameters(model):,} trainable parameters')
    
    return model