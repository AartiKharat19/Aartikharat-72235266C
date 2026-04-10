import torch
import torch.nn as nn
import math

# -----------------------------
# 1. Positional Encoding
# -----------------------------
# Adds position information to word embeddings
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        # Formula for positional encoding
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # Add positional encoding to input
        return x + self.pe[:, :x.size(1)]


# -----------------------------
# 2. Multi-Head Attention
# -----------------------------
# Learns relationships between words
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        # Linear layers for Query, Key, Value
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        
        self.fc = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size = x.shape[0]
        
        # Create Q, K, V
        Q = self.q(x)
        K = self.k(x)
        V = self.v(x)
        
        # Split into multiple heads
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention calculation
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention = torch.softmax(scores, dim=-1)
        
        # Multiply attention with values
        out = torch.matmul(attention, V)
        
        # Combine heads
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.head_dim)
        
        return self.fc(out)


# -----------------------------
# 3. Feed Forward Network
# -----------------------------
# Applies non-linearity and improves representation
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


# -----------------------------
# 4. Encoder Layer
# -----------------------------
# Combines attention + feed forward + normalization
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        
        self.ff = FeedForward(d_model, d_ff)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Attention + residual connection
        x = self.norm1(x + self.attn(x))
        
        # Feed forward + residual connection
        x = self.norm2(x + self.ff(x))
        
        return x


# -----------------------------
# 5. Transformer Model
# -----------------------------
class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff):
        super().__init__()
        
        # Convert words to vectors
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Add positional information
        self.pos = PositionalEncoding(d_model)
        
        # Stack multiple encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])
        
        # Final output layer
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # Step 1: Embedding
        x = self.embedding(x)
        
        # Step 2: Add positional encoding
        x = self.pos(x)
        
        # Step 3: Pass through encoder layers
        for layer in self.layers:
            x = layer(x)
        
        # Step 4: Final output
        return self.fc(x)


# -----------------------------
# 6. Testing the Model
# -----------------------------
if __name__ == "__main__":
    
    vocab_size = 1000
    model = Transformer(vocab_size, d_model=64, num_heads=8, num_layers=2, d_ff=256)
    
    # Dummy input: batch_size=32, sequence_length=10
    x = torch.randint(0, vocab_size, (32, 10))
    
    output = model(x)
    
    print("Output Shape:", output.shape)