import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        #self.dropout = nn.Dropout(dropout)
        # Will be overwritten when loading ONMT weights
        pe = torch.zeros(1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x
        #return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """ONMT-compatible multi-head attention with separate Q/K/V projections."""
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        self.linear_query = nn.Linear(d_model, d_model)
        self.linear_keys = nn.Linear(d_model, d_model)
        self.linear_values = nn.Linear(d_model, d_model)
        self.final_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None, key_padding_mask=None):
        batch_size = query.size(0)
        
        # Project and reshape: [batch, seq, d_model] -> [batch, heads, seq, head_dim]
        q = self.linear_query(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.linear_keys(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.linear_values(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply causal mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        
        # Apply key padding mask
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.final_linear(out)

class EncoderLayer(nn.Module):
    """ONMT-compatible encoder layer with PRE-LN."""
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1, ln_eps=1e-6):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.w_1 = nn.Linear(d_model, ff_dim)
        self.w_2 = nn.Linear(ff_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model, eps=ln_eps)  # before self-attn
        self.ff_layer_norm = nn.LayerNorm(d_model, eps=ln_eps)  # before FFN
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_key_padding_mask=None):
        # Pre-LN self-attention
        input_norm = self.layer_norm(x)
        context = self.self_attn(input_norm, input_norm, input_norm, 
                                  key_padding_mask=src_key_padding_mask)
        x = self.dropout(context) + x
        
        # Pre-LN FFN
        ff_norm = self.ff_layer_norm(x)
        ff_out = self.w_2(self.dropout(torch.relu(self.w_1(ff_norm))))
        x = self.dropout(ff_out) + x
        return x

class DecoderLayer(nn.Module):
    """ONMT-compatible decoder layer with self-attn + cross-attn."""
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1, ln_eps=1e-6):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.context_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
        )
        self.layer_norm_1 = nn.LayerNorm(d_model, eps=ln_eps)  # after self-attn
        self.layer_norm_2 = nn.LayerNorm(d_model, eps=ln_eps)  # after cross-attn
        self.ff_layer_norm = nn.LayerNorm(d_model, eps=ln_eps)  # after FFN
        self.dropout = nn.Dropout(dropout)

    # def forward(self, x, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
    #     # Self-attention (causal)
    #     residual = x
    #     x = self.self_attn(x, x, x, mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
    #     x = self.dropout(x)
    #     x = self.layer_norm_1(residual + x)
        
    #     # Cross-attention to encoder
    #     residual = x
    #     x = self.context_attn(x, memory, memory, key_padding_mask=memory_key_padding_mask)
    #     x = self.dropout(x)
    #     x = self.layer_norm_2(residual + x)
        
    #     # FFN
    #     residual = x
    #     x = self.feed_forward(x)
    #     x = self.dropout(x)
    #     x = self.ff_layer_norm(residual + x)
    #     return x

    def forward(self, x, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        
        # 1. Self-attention (Pre-Norm)
        residual = x
        x_norm = self.layer_norm_1(x) # Apply LayerNorm BEFORE self-attn
        x_attn = self.self_attn(x_norm, x_norm, x_norm, mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
        x = residual + self.dropout(x_attn) # Add residual *before* applying LayerNorm

        # 2. Cross-attention (Pre-Norm)
        residual = x
        x_norm = self.layer_norm_2(x) # Apply LayerNorm BEFORE cross-attn
        x_attn = self.context_attn(x_norm, memory, memory, key_padding_mask=memory_key_padding_mask)
        x = residual + self.dropout(x_attn) # Add residual *before* applying LayerNorm

        # 3. FFN (Pre-Norm)
        residual = x
        # Note: The ONMT checkpoint structure suggests the layer_norm for FFN is part of the FFN *sublayer*, 
        # but the standard Pre-Norm flow applies it to the input 'x' before FFN calculation.
        # Given the checkpoint names, the `feed_forward.layer_norm` parameter is likely NOT used 
        # for Pre-Norm layer normalization, but for the FFN inner sublayer normalization 
        # if the ONMT implementation is complex. 
        # To match standard Pre-Norm:
        x_norm = self.ff_layer_norm(x) # Use your FFN Layernorm before FFN
        x_ffn = self.feed_forward(x_norm)
        x = residual + self.dropout(x_ffn) # Add residual *before* applying LayerNorm

        return x

class EncoderDecoderClassifier(nn.Module):
    """Model A: Full encoder-decoder classifier for guided retrosynthesis."""
    
    def __init__(self, config, vocab_size):
        super().__init__()
        self.config = config
        self.pad_token_id = config.classifier_guidance.model.pad_token_id
        self.d_model = config.classifier_guidance.model.d_model
        self.num_heads = config.classifier_guidance.model.num_heads
        self.ff_dim = config.classifier_guidance.model.ff_dim
        self.enc_layers = config.classifier_guidance.model.enc_layers
        self.dec_layers = config.classifier_guidance.model.dec_layers
        self.num_classes = config.classifier_guidance.model.num_classes
        self.dropout = config.classifier_guidance.model.dropout
        
        # Separate embeddings (ONMT has separate encoder/decoder embeddings)
        self.encoder_embedding = nn.Embedding(vocab_size, self.d_model)
        self.decoder_embedding = nn.Embedding(vocab_size, self.d_model)
        self.encoder_pos = PositionalEncoding(self.d_model, dropout=self.dropout)
        self.decoder_pos = PositionalEncoding(self.d_model, dropout=self.dropout)
        
        # Encoder
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(self.d_model, self.num_heads, self.ff_dim, self.dropout) for _ in range(self.enc_layers)
        ])
        self.encoder_norm = nn.LayerNorm(self.d_model)
        
        # Decoder
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(self.d_model, self.num_heads, self.ff_dim, self.dropout) for _ in range(self.dec_layers)
        ])
        self.decoder_norm = nn.LayerNorm(self.d_model)
        
        # Classification head
        self.classifier = nn.Linear(self.d_model, self.num_classes)

    def generate_causal_mask(self, seq_len, device):
        return torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()

    def forward(self, product, reactants, return_all_positions=False):
        """
        Args:
            product: [batch, src_len] product SMILES tokens
            reactants: [batch, tgt_len] reactant SMILES tokens
            return_all_positions: if True, return [batch, tgt_len, num_classes]
        """
        src_pad_mask = (product == self.pad_token_id)
        tgt_pad_mask = (reactants == self.pad_token_id)
        tgt_mask = self.generate_causal_mask(reactants.size(1), reactants.device)
        
        # Encode (the source of translation, product in retrosynthesis)
        x = self.encoder_embedding(product) * math.sqrt(self.d_model)
        x = self.encoder_pos(x)
        for layer in self.encoder_layers:
            x = layer(x, src_key_padding_mask=src_pad_mask)
        memory = self.encoder_norm(x)
        
        # Decode
        x = self.decoder_embedding(reactants) * math.sqrt(self.d_model)
        x = self.decoder_pos(x)
        for layer in self.decoder_layers:
            x = layer(x, memory, tgt_mask=tgt_mask, 
                     tgt_key_padding_mask=tgt_pad_mask,
                     memory_key_padding_mask=src_pad_mask)
        decoded = self.decoder_norm(x)
        
        if return_all_positions:
            return self.classifier(decoded)
        else:
            # Last non-padded position
            seq_lens = (~tgt_pad_mask).sum(dim=1) - 1
            batch_idx = torch.arange(decoded.size(0), device=decoded.device)
            return self.classifier(decoded[batch_idx, seq_lens])

    def load_onmt_weights(self, checkpoint_path, freeze_pretrained=True):
        """Load ONMT checkpoint into EncoderDecoderClassifier."""
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        onmt_state = ckpt['model']
        
        new_state = self.state_dict()
        
        # === Embeddings ===
        new_state['encoder_embedding.weight'] = onmt_state['encoder.embeddings.make_embedding.emb_luts.0.weight']
        new_state['decoder_embedding.weight'] = onmt_state['decoder.embeddings.make_embedding.emb_luts.0.weight']
        
        # === Positional encodings (transpose from [seq, 1, dim] to [1, seq, dim]) ===
        enc_pe = onmt_state['encoder.embeddings.make_embedding.pe.pe'].squeeze(1).unsqueeze(0)
        dec_pe = onmt_state['decoder.embeddings.make_embedding.pe.pe'].squeeze(1).unsqueeze(0)
        new_state['encoder_pos.pe'] = enc_pe
        new_state['decoder_pos.pe'] = dec_pe
        
        # === Encoder layers ===
        for i in range(6):
            prefix_onmt = f'encoder.transformer.{i}'
            prefix_new = f'encoder_layers.{i}'
            
            # Self-attention
            for proj in ['linear_keys', 'linear_values', 'linear_query', 'final_linear']:
                for param in ['weight', 'bias']:
                    new_state[f'{prefix_new}.self_attn.{proj}.{param}'] = onmt_state[f'{prefix_onmt}.self_attn.{proj}.{param}']
            
            # FFN
            # FFN - change these lines in load_onmt_weights for encoder layers:
            new_state[f'{prefix_new}.w_1.weight'] = onmt_state[f'{prefix_onmt}.feed_forward.w_1.weight']
            new_state[f'{prefix_new}.w_1.bias'] = onmt_state[f'{prefix_onmt}.feed_forward.w_1.bias']
            new_state[f'{prefix_new}.w_2.weight'] = onmt_state[f'{prefix_onmt}.feed_forward.w_2.weight']
            new_state[f'{prefix_new}.w_2.bias'] = onmt_state[f'{prefix_onmt}.feed_forward.w_2.bias']
            # new_state[f'{prefix_new}.feed_forward.0.weight'] = onmt_state[f'{prefix_onmt}.feed_forward.w_1.weight']
            # new_state[f'{prefix_new}.feed_forward.0.bias'] = onmt_state[f'{prefix_onmt}.feed_forward.w_1.bias']
            # new_state[f'{prefix_new}.feed_forward.3.weight'] = onmt_state[f'{prefix_onmt}.feed_forward.w_2.weight']
            # new_state[f'{prefix_new}.feed_forward.3.bias'] = onmt_state[f'{prefix_onmt}.feed_forward.w_2.bias']
            
            # Layer norms
            new_state[f'{prefix_new}.layer_norm.weight'] = onmt_state[f'{prefix_onmt}.layer_norm.weight']
            new_state[f'{prefix_new}.layer_norm.bias'] = onmt_state[f'{prefix_onmt}.layer_norm.bias']
            new_state[f'{prefix_new}.ff_layer_norm.weight'] = onmt_state[f'{prefix_onmt}.feed_forward.layer_norm.weight']
            new_state[f'{prefix_new}.ff_layer_norm.bias'] = onmt_state[f'{prefix_onmt}.feed_forward.layer_norm.bias']
        
        # Encoder final norm
        new_state['encoder_norm.weight'] = onmt_state['encoder.layer_norm.weight']
        new_state['encoder_norm.bias'] = onmt_state['encoder.layer_norm.bias']
        
        # === Decoder layers ===
        for i in range(6):
            prefix_onmt = f'decoder.transformer_layers.{i}'
            prefix_new = f'decoder_layers.{i}'
            
            # Self-attention
            for proj in ['linear_keys', 'linear_values', 'linear_query', 'final_linear']:
                for param in ['weight', 'bias']:
                    new_state[f'{prefix_new}.self_attn.{proj}.{param}'] = onmt_state[f'{prefix_onmt}.self_attn.{proj}.{param}']
            
            # Cross-attention (context_attn)
            for proj in ['linear_keys', 'linear_values', 'linear_query', 'final_linear']:
                for param in ['weight', 'bias']:
                    new_state[f'{prefix_new}.context_attn.{proj}.{param}'] = onmt_state[f'{prefix_onmt}.context_attn.{proj}.{param}']
            
            # FFN
            new_state[f'{prefix_new}.feed_forward.0.weight'] = onmt_state[f'{prefix_onmt}.feed_forward.w_1.weight']
            new_state[f'{prefix_new}.feed_forward.0.bias'] = onmt_state[f'{prefix_onmt}.feed_forward.w_1.bias']
            new_state[f'{prefix_new}.feed_forward.3.weight'] = onmt_state[f'{prefix_onmt}.feed_forward.w_2.weight']
            new_state[f'{prefix_new}.feed_forward.3.bias'] = onmt_state[f'{prefix_onmt}.feed_forward.w_2.bias']
            
            # Layer norms
            new_state[f'{prefix_new}.layer_norm_1.weight'] = onmt_state[f'{prefix_onmt}.layer_norm_1.weight']
            new_state[f'{prefix_new}.layer_norm_1.bias'] = onmt_state[f'{prefix_onmt}.layer_norm_1.bias']
            new_state[f'{prefix_new}.layer_norm_2.weight'] = onmt_state[f'{prefix_onmt}.layer_norm_2.weight']
            new_state[f'{prefix_new}.layer_norm_2.bias'] = onmt_state[f'{prefix_onmt}.layer_norm_2.bias']
            new_state[f'{prefix_new}.ff_layer_norm.weight'] = onmt_state[f'{prefix_onmt}.feed_forward.layer_norm.weight']
            new_state[f'{prefix_new}.ff_layer_norm.bias'] = onmt_state[f'{prefix_onmt}.feed_forward.layer_norm.bias']
        
        # Decoder final norm
        new_state['decoder_norm.weight'] = onmt_state['decoder.layer_norm.weight']
        new_state['decoder_norm.bias'] = onmt_state['decoder.layer_norm.bias']
        
        self.load_state_dict(new_state)
        
        if freeze_pretrained:
            # Freeze everything except classifier
            for name, param in self.named_parameters():
                if 'classifier' not in name:
                    param.requires_grad = False
        
        return self
