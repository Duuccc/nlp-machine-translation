import torch
import torch.nn as nn
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim, encoder_dim, use_coverage=True):
        """
        Bahdanau (additive) attention mechanism with coverage
        
        Args:
            hidden_dim: Dimension of decoder hidden state
            encoder_dim: Dimension of encoder outputs
            use_coverage: Use coverage mechanism to prevent repetition
        """
        super(BahdanauAttention, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.encoder_dim = encoder_dim
        self.use_coverage = use_coverage
        
        # Linear transformations
        self.W1 = nn.Linear(hidden_dim, hidden_dim)
        self.W2 = nn.Linear(encoder_dim, hidden_dim)
        self.V = nn.Linear(hidden_dim, 1)
        
        # Coverage mechanism
        if use_coverage:
            self.W_coverage = nn.Linear(1, hidden_dim)
    
    def forward(self, decoder_hidden, encoder_outputs, mask=None, coverage=None):
        """
        Args:
            decoder_hidden: Current decoder hidden state [batch_size, hidden_dim]
            encoder_outputs: All encoder outputs [batch_size, src_len, encoder_dim]
            mask: Mask for padded positions [batch_size, src_len]
            coverage: Coverage vector [batch_size, src_len] (sum of past attention)
        
        Returns:
            context: Context vector [batch_size, encoder_dim]
            attention_weights: Attention weights [batch_size, src_len]
            coverage: Updated coverage vector [batch_size, src_len]
        """
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        # decoder_hidden: [batch_size, hidden_dim]
        # Expand to [batch_size, src_len, hidden_dim]
        decoder_hidden = decoder_hidden.unsqueeze(1).repeat(1, src_len, 1)
        
        # Calculate attention scores
        # energy: [batch_size, src_len, hidden_dim]
        energy = torch.tanh(self.W1(decoder_hidden) + self.W2(encoder_outputs))
        
        # Add coverage to prevent attending to same positions
        if self.use_coverage and coverage is not None:
            # coverage: [batch_size, src_len] -> [batch_size, src_len, 1]
            coverage_input = coverage.unsqueeze(2)
            energy = energy + torch.tanh(self.W_coverage(coverage_input))
        
        # attention_scores: [batch_size, src_len]
        attention_scores = self.V(energy).squeeze(2)
        
        # Apply mask if provided
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e10)
        
        # Calculate attention weights using softmax
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Update coverage (sum of all past attention weights)
        if self.use_coverage:
            if coverage is None:
                coverage = attention_weights
            else:
                coverage = coverage + attention_weights
        
        # Calculate context vector
        # attention_weights: [batch_size, 1, src_len]
        # encoder_outputs: [batch_size, src_len, encoder_dim]
        # context: [batch_size, encoder_dim]
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        
        return context, attention_weights, coverage