import torch

class ONMTGeneratorWrapper:
    """
    Efficiently get generator logits at all positions using teacher forcing.
    """
    
    def __init__(self, onmt_model, fields, device):
        """
        Args:
            onmt_model: The ONMT NMTModel (not the Translator!)
                        Access via translator.model
            fields: ONMT fields dict (translator.fields)
            device: torch device
        """
        self.model = onmt_model
        self.fields = fields
        self.device = device
        
        # Get vocabularies
        self.src_vocab = fields['src'].base_field.vocab
        self.tgt_vocab = fields['tgt'].base_field.vocab
        
        self.pad_idx = self.tgt_vocab.stoi['<blank>']
        self.bos_idx = self.tgt_vocab.stoi['<s>']
        
    def get_all_position_logits(self, src_tensor, tgt_tensor, src_lengths):
        """
        Get generator logits at all positions using teacher forcing.
        
        Args:
            src_tensor: (batch, src_len) - source/product token indices
            tgt_tensor: (batch, tgt_len) - target/reactant token indices
            src_lengths: (batch,) - actual source lengths
        
        Returns:
            logits: (batch, tgt_len-1, vocab_size)
        """
        self.model.eval()
        
        with torch.no_grad():
            # Convert to ONMT format: (seq_len, batch, 1)
            src = src_tensor.transpose(0, 1).unsqueeze(-1)  # (src_len, batch, 1)
            tgt = tgt_tensor.transpose(0, 1).unsqueeze(-1)  # (tgt_len, batch, 1)
            
            # 1. Encode
            enc_states, memory_bank, src_lengths_out = self.model.encoder(
                src, src_lengths
            )
            
            # 2. Initialize decoder
            self.model.decoder.init_state(src, memory_bank, enc_states)
            
            # 3. Decode all at once (step=None triggers training-style forward)
            dec_out, attns = self.model.decoder(
                tgt[:-1],  # Exclude last token
                memory_bank,
                memory_lengths=src_lengths_out,
                step=None  # THIS IS THE KEY - processes all positions!
            )
            
            # 4. Project to vocabulary
            # dec_out: (tgt_len-1, batch, hidden)
            logits = self.model.generator(dec_out)  # (tgt_len-1, batch, vocab)
            
            # Transpose to (batch, tgt_len-1, vocab)
            logits = logits.transpose(0, 1)
            
            return logits