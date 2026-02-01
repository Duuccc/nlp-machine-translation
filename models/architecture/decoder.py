import torch
import torch.nn as nn
from models.architectures.attention import BahdanauAttention

class Decoder(nn.Module):
    def __init__(self, output_dim, embedding_dim, hidden_dim, num_layers, dropout, encoder_dim):
        """
        Decoder with attention mechanism
        
        Args:
            output_dim: Size of target vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden states
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            encoder_dim: Dimension of encoder outputs
        """
        super(Decoder, self).__init__()
        
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(output_dim, embedding_dim, padding_idx=0)
        
        # Attention mechanism
        self.attention = BahdanauAttention(hidden_dim, encoder_dim)
        
        # LSTM layer (input is embedding + context vector)
        self.lstm = nn.LSTM(
            embedding_dim + encoder_dim,
            hidden_dim,
            num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Output layer
        self.fc_out = nn.Linear(hidden_dim + encoder_dim + embedding_dim, output_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input, hidden, cell, encoder_outputs, mask=None, coverage=None):
        """
        Args:
            input: Current input token [batch_size]
            hidden: Previous hidden state [num_layers, batch_size, hidden_dim]
            cell: Previous cell state [num_layers, batch_size, hidden_dim]
            encoder_outputs: All encoder outputs [batch_size, src_len, encoder_dim]
            mask: Mask for padded positions [batch_size, src_len]
            coverage: Coverage vector for repetition prevention
        
        Returns:
            prediction: Output predictions [batch_size, output_dim]
            hidden: Updated hidden state [num_layers, batch_size, hidden_dim]
            cell: Updated cell state [num_layers, batch_size, hidden_dim]
            attention_weights: Attention weights [batch_size, src_len]
            coverage: Updated coverage vector
        """
        # input: [batch_size] -> [batch_size, 1]
        input = input.unsqueeze(1)
        
        # Embed input
        embedded = self.dropout(self.embedding(input))
        # embedded: [batch_size, 1, embedding_dim]
        
        # Calculate attention using the top layer hidden state
        # hidden[-1]: [batch_size, hidden_dim]
        context, attention_weights, coverage = self.attention(
            hidden[-1], encoder_outputs, mask, coverage
        )
        # context: [batch_size, encoder_dim]
        
        # Concatenate embedded input and context vector
        # context: [batch_size, encoder_dim] -> [batch_size, 1, encoder_dim]
        context = context.unsqueeze(1)
        lstm_input = torch.cat([embedded, context], dim=2)
        # lstm_input: [batch_size, 1, embedding_dim + encoder_dim]
        
        # Pass through LSTM
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        # output: [batch_size, 1, hidden_dim]
        
        # Remove sequence dimension
        output = output.squeeze(1)
        embedded = embedded.squeeze(1)
        context = context.squeeze(1)
        
        # Concatenate output, context, and embedding for prediction
        prediction_input = torch.cat([output, context, embedded], dim=1)
        # prediction_input: [batch_size, hidden_dim + encoder_dim + embedding_dim]
        
        # Generate prediction
        prediction = self.fc_out(prediction_input)
        # prediction: [batch_size, output_dim]
        
        return prediction, hidden, cell, attention_weights, coverage