import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim, num_layers, dropout, bidirectional=True):
        """
        Encoder using LSTM
        
        Args:
            input_dim: Size of source vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden states
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
        """
        super(Encoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # Embedding layer
        self.embedding = nn.Embedding(input_dim, embedding_dim, padding_idx=0)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Linear layer to project bidirectional hidden states
        if bidirectional:
            self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
            self.fc_cell = nn.Linear(hidden_dim * 2, hidden_dim)
    
    def forward(self, src, src_lengths):
        """
        Args:
            src: Source sequences [batch_size, src_len]
            src_lengths: Original lengths of source sequences [batch_size]
        
        Returns:
            outputs: All hidden states [batch_size, src_len, hidden_dim * num_directions]
            hidden: Final hidden state [num_layers, batch_size, hidden_dim]
            cell: Final cell state [num_layers, batch_size, hidden_dim]
        """
        # Embed source sequences
        embedded = self.dropout(self.embedding(src))
        # embedded: [batch_size, src_len, embedding_dim]
        
        # Pack padded sequences
        packed_embedded = nn.utils.rnn.pack_padded_sequence(
            embedded, 
            src_lengths.cpu(), 
            batch_first=True, 
            enforce_sorted=False
        )
        
        # Pass through LSTM
        packed_outputs, (hidden, cell) = self.lstm(packed_embedded)
        
        # Unpack sequences
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        # outputs: [batch_size, src_len, hidden_dim * num_directions]
        
        # If bidirectional, concatenate forward and backward hidden states
        if self.bidirectional:
            # hidden: [num_layers * 2, batch_size, hidden_dim]
            # Reshape to [num_layers, batch_size, hidden_dim * 2]
            hidden = hidden.view(self.num_layers, 2, -1, self.hidden_dim)
            hidden = torch.cat([hidden[:, 0, :, :], hidden[:, 1, :, :]], dim=2)
            
            cell = cell.view(self.num_layers, 2, -1, self.hidden_dim)
            cell = torch.cat([cell[:, 0, :, :], cell[:, 1, :, :]], dim=2)
            
            # Project to hidden_dim
            hidden = torch.tanh(self.fc_hidden(hidden))
            cell = torch.tanh(self.fc_cell(cell))
        
        return outputs, hidden, cell