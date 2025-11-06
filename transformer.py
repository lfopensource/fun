# Minimal Transformer from scratch in PyTorch
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# Utilities: masks & positions
# -----------------------------
def causal_mask(sz: int, device=None):
    # [1, 1, sz, sz] with -inf above diagonal
    m = torch.full((sz, sz), float("-inf"), device=device)
    m = torch.triu(m, diagonal=1)
    return m.unsqueeze(0).unsqueeze(0)

def padding_mask(seq, pad_id):
    # seq: [B, T] -> [B, 1, 1, T], True where we should mask
    return (seq == pad_id).unsqueeze(1).unsqueeze(2)

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        # x: [B, T, D]
        return x + self.pe[:, : x.size(1), :]

# -----------------------------
# Multi-Head Attention
# -----------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.h = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, attn_mask=None, key_padding_mask=None):
        # q,k,v: [B, T, D]
        B, Tq, _ = q.size()
        Tk = k.size(1)

        Q = self.q_proj(q).view(B, Tq, self.h, self.d_head).transpose(1, 2)  # [B, H, Tq, Dh]
        K = self.k_proj(k).view(B, Tk, self.h, self.d_head).transpose(1, 2)  # [B, H, Tk, Dh]
        V = self.v_proj(v).view(B, Tk, self.h, self.d_head).transpose(1, 2)  # [B, H, Tk, Dh]

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, Tq, Tk]

        # Add masks: attn_mask (e.g., causal), key_padding_mask (pad tokens)
        if attn_mask is not None:
            scores = scores + attn_mask  # broadcast ok if [1,1,Tq,Tk] or [B,1,Tq,Tk]
        if key_padding_mask is not None:
            # key_padding_mask: [B, 1, 1, Tk] == True where we mask -> set -inf
            scores = scores.masked_fill(key_padding_mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = attn @ V  # [B, H, Tq, Dh]
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.d_model)  # [B, Tq, D]
        return self.o_proj(out)

# -----------------------------
# Feed Forward
# -----------------------------
class PositionwiseFFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.0, activation=nn.ReLU()):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.act = activation
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(self.act(self.fc1(x))))

# -----------------------------
# Encoder/Decoder layers
# -----------------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout=0.0):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_key_padding_mask=None):
        # Self-attention (no causal mask)
        attn_out = self.self_attn(x, x, x, attn_mask=None, key_padding_mask=src_key_padding_mask)
        x = self.norm1(x + self.drop(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.drop(ffn_out))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout=0.0):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, enc_out, tgt_causal_mask, tgt_key_padding_mask=None, src_key_padding_mask=None):
        # Masked self-attention
        x_sa = self.self_attn(x, x, x, attn_mask=tgt_causal_mask, key_padding_mask=tgt_key_padding_mask)
        x = self.norm1(x + self.drop(x_sa))
        # Cross-attention: queries from decoder, keys/values from encoder
        x_ca = self.cross_attn(x, enc_out, enc_out, attn_mask=None, key_padding_mask=src_key_padding_mask)
        x = self.norm2(x + self.drop(x_ca))
        x_ff = self.ffn(x)
        x = self.norm3(x + self.drop(x_ff))
        return x

# -----------------------------
# Stacks: Encoder / Decoder
# -----------------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, N, heads, d_ff, pad_id=0, dropout=0.0, max_len=10000):
        super().__init__()
        self.pad_id = pad_id
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, heads, d_ff, dropout) for _ in range(N)])
        self.drop = nn.Dropout(dropout)

    def forward(self, src_ids):
        # src_ids: [B, T]
        src_key_mask = padding_mask(src_ids, self.pad_id)  # [B,1,1,T]
        x = self.drop(self.pos(self.tok(src_ids)))
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=src_key_mask)
        return x, src_key_mask  # enc_out, mask for keys

class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, N, heads, d_ff, pad_id=0, dropout=0.0, max_len=10000):
        super().__init__()
        self.pad_id = pad_id
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, heads, d_ff, dropout) for _ in range(N)])
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tgt_ids, enc_out, src_key_mask):
        # tgt_ids: [B, Tt]
        B, Tt = tgt_ids.size()
        device = tgt_ids.device
        tgt_key_mask = padding_mask(tgt_ids, self.pad_id)  # [B,1,1,Tt]
        tgt_cmask = causal_mask(Tt, device=device)         # [1,1,Tt,Tt]

        x = self.drop(self.pos(self.tok(tgt_ids)))
        for layer in self.layers:
            x = layer(x, enc_out, tgt_cmask, tgt_key_padding_mask=tgt_key_mask, src_key_padding_mask=src_key_mask)
        logits = self.proj(x)  # [B, Tt, V]
        return logits

# -----------------------------
# Full Encoder–Decoder Model
# -----------------------------
class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, N=6, heads=8, d_ff=2048, pad_id=0, dropout=0.1, max_len=10000, share_embeddings=False):
        super().__init__()
        self.encoder = Encoder(src_vocab, d_model, N, heads, d_ff, pad_id, dropout, max_len)
        self.decoder = Decoder(tgt_vocab, d_model, N, heads, d_ff, pad_id, dropout, max_len)
        if share_embeddings:
            assert src_vocab == tgt_vocab
            self.decoder.tok.weight = self.encoder.tok.weight

    def forward(self, src_ids, tgt_in_ids):
        # teacher forcing: feed <BOS>..y_{t-1} as tgt_in_ids
        enc_out, src_key_mask = self.encoder(src_ids)
        logits = self.decoder(tgt_in_ids, enc_out, src_key_mask)
        return logits  # [B, Tt, V]

# -----------------------------
# Optional: Decoder-only LM (GPT-ish)
# -----------------------------
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=512, N=8, heads=8, d_ff=2048, pad_id=0, dropout=0.1, max_len=10000):
        super().__init__()
        self.pad_id = pad_id
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, heads, d_ff, dropout) for _ in range(N)])
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids):
        # ids: [B, T], causal self-attn only
        B, T = ids.size()
        device = ids.device
        key_mask = padding_mask(ids, self.pad_id)  # [B,1,1,T]
        c_mask = causal_mask(T, device=device)     # [1,1,T,T]

        x = self.drop(self.pos(self.tok(ids)))
        # reuse DecoderLayer with cross-attn disabled by passing enc_out=x and masks tuned
        # but simpler: do masked self-attn only path inside the layer: we’ll hack enc_out=x and src_key_mask=None
        for layer in self.layers:
            # For LM, ignore cross-attn: pass enc_out=x but set src_key_padding_mask=None → layer acts like GPT block
            x = layer(x, enc_out=x, tgt_causal_mask=c_mask, tgt_key_padding_mask=key_mask, src_key_padding_mask=None)
        return self.proj(x)

# -----------------------------
# Tiny sanity check / toy usage
# -----------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    V = 100  # toy vocab
    pad = 0
    B, Ts, Tt = 2, 7, 6

    model = Transformer(src_vocab=V, tgt_vocab=V, d_model=128, N=2, heads=4, d_ff=256, pad_id=pad, dropout=0.1)
    src = torch.randint(1, V, (B, Ts))
    tgt_in = torch.randint(1, V, (B, Tt))  # e.g., <BOS> y0..y_{t-1}
    tgt_out = torch.randint(1, V, (B, Tt)) # supervised targets

    logits = model(src, tgt_in)         # [B, Tt, V]
    loss = F.cross_entropy(logits.view(-1, V), tgt_out.view(-1))
    loss.backward()
    print("ok, loss:", float(loss.detach()))
