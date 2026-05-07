import hydra
from torch.utils.data import Dataset, DataLoader
import torch
from torch.nn import functional as F
import pandas as pd 
import ast
import os
import re

from multiguide.helpers import PROJECT_ROOT
from multiguide.dataset.helpers import smi_tokenizer, get_vocab_from_trained_model

def get_separator(
    config
):
    vocab = get_vocab_from_trained_model(config.classifier_guidance.onmt_checkpoint_path)
    token_to_idx = {token: idx for idx, token in enumerate(vocab)}
    unk_idx = vocab.index('<unk>')
    separator_idx = [token_to_idx.get(token, unk_idx) for token in smi_tokenizer(config.classifier_guidance.dataset.separator)[0].split(' ')]
    return separator_idx

def mask_blank_tokens(
    config,
    reactant_batch,
    product_batch
):
    '''
        mask blank tokens in reactant_batch
    '''
    vocab = get_vocab_from_trained_model(config.classifier_guidance.onmt_checkpoint_path)
    blank_idx = vocab.index('<blank>')
    blank_token_mask = (reactant_batch==blank_idx)
    # 1. Setup dimensions
    batch_size, seq_len = reactant_batch.shape
    new_len = product_batch.shape[1]
    total_len = seq_len + new_len
    # 2. Left-align the existing reactant tokens
    # Using argsort on the mask (False=0, True=1) pushes data to the left
    shift_indices = torch.argsort(blank_token_mask.int(), dim=1)
    shifted_reactants = torch.gather(reactant_batch, 1, shift_indices)
    # 3. Create a larger destination tensor filled with your padding value (e.g., 1)
    final_batch = torch.full((batch_size, total_len), 1,
                            dtype=reactant_batch.dtype,
                            device=reactant_batch.device)
    # 4. Copy the shifted reactants into the start of final_batch
    # We only copy the original seq_len columns
    final_batch[:, :seq_len] = shifted_reactants
    # 5. Create a mask for where the new_val tokens should go
    # lengths = number of non-padding tokens in each row
    lengths = (~blank_token_mask).sum(dim=1)
    # Generate a grid of indices [0...total_len]
    range_grid = torch.arange(total_len, device=reactant_batch.device).unsqueeze(0)
    # The insertion mask is True where the index is between 'length' and 'length + new_len'
    insertion_mask = (range_grid >= lengths.unsqueeze(1)) & (range_grid < (lengths + new_len).unsqueeze(1))
    # 6. Bulk insert new_val tokens
    final_batch[insertion_mask] = product_batch.reshape(-1)
    # cut off excess blank tokens
    first_idx = (final_batch==1).int().argmax(-1).max()
    final_batch = final_batch[:, :first_idx]
    return final_batch

class MoleculeDataset(Dataset):
    """
    Dataset for partial SMILES sequences with property labels.

    Args:
        sequences: list of partial reactant SMILES strings
        properties: list of property values (class int or float)
        full_lengths: list of full sequence lengths
        config: hydra config
        product_sequences: list of product SMILES (required for ranking loss)
        conditional_sequences: list of conditional precursor SMILES (for tanimoto).
            Can contain empty strings for wrong-token samples.
    """

    def __init__(self, sequences, properties, full_lengths, config,
                 product_sequences=None, conditional_sequences=None):
        self.sequences = sequences
        self.properties = properties
        self.full_lengths = [f + 2 for f in full_lengths]  # for start and end tokens
        self.config = config

        # Handle optional product sequences
        if product_sequences is not None:
            assert len(sequences) == len(product_sequences)
            self.product_sequences = product_sequences
        else:
            self.product_sequences = [None] * len(sequences)

        # Handle optional conditional sequences (tanimoto precursor)
        if conditional_sequences is not None:
            assert len(sequences) == len(conditional_sequences)
            self.has_conditional = True
            self.conditional_sequences = conditional_sequences
        else:
            self.has_conditional = False
            self.conditional_sequences = [None] * len(sequences)

        # Vocab setup
        self.all_chars_path = os.path.join(
            PROJECT_ROOT, 'data',
            config.classifier_guidance.dataset.vocab_file
        )
        self.vocab = get_vocab_from_trained_model(
            config.classifier_guidance.onmt_checkpoint_path
        )
        self.char_to_idx = {c: i for i, c in enumerate(self.vocab)}
        self.pad_idx = self.char_to_idx['<blank>']
        self.start_idx = self.char_to_idx['<s>']
        self.end_idx = self.char_to_idx['</s>']
        self.unk_idx = self.char_to_idx['<unk>']

        # Preload
        self.processed_data = []
        self.src_lengths = []
        self._preload_data()

    def _tokenize(self, tokens):
        """Convert token strings to index tensor."""
        indices = [self.char_to_idx.get(t, self.unk_idx) for t in tokens]
        return torch.tensor(indices, dtype=torch.long)

    def _tokenize_smiles(self, smiles_str):
        """Tokenize a SMILES string. Returns (tensor, num_tokens)."""
        tokens_str, _ = smi_tokenizer(str(smiles_str))
        tokens = tokens_str.split(" ")
        return self._tokenize(tokens), len(tokens)

    def _preload_data(self):
        """Preload and process all data into tensors."""
        for seq, product_seq, cond_seq, prop, full_length in zip(
            self.sequences, self.product_sequences,
            self.conditional_sequences, self.properties, self.full_lengths
        ):
            reactant_seq_id, original_len, product_id = self._process_reactant_product(
                str(seq), str(product_seq) if product_seq is not None else None
            )
            # Tokenize conditional precursor if present
            if self.has_conditional and cond_seq and str(cond_seq).strip():
                cond_id, _ = self._tokenize_smiles(cond_seq)
            else:
                # Empty tensor for missing conditional (wrong-token samples)
                cond_id = torch.tensor([], dtype=torch.long)
            self.src_lengths.append(original_len)
            self.processed_data.append(
                (reactant_seq_id, product_id, cond_id, prop, full_length)
            )

    def _process_reactant_product(self, seq, product_seq):
        """
        Tokenize reactant and product sequences.

        Returns:
            reactant_seq_id: tokenized reactant tensor
            original_len: length for bucketing
            product_id: tokenized product tensor (empty if not needed)
        """
        cfg = self.config.classifier_guidance

        if cfg.dataset.old_columns:
            # Old format: reactant>>product in a single 'rxn' column
            if cfg.with_product:
                parts = re.split(r'>>(?=[^>])', seq)
                assert len(parts) == 2, f'Invalid sequence: {seq}'
                reactant_seq_id, original_len = self._tokenize_smiles(parts[0])

                if cfg.train.with_ranking_loss:
                    product_id, _ = self._tokenize_smiles(parts[1])
                else:
                    # Keep together
                    reactant_seq_id, _ = self._tokenize_smiles(seq)
                    product_id = torch.tensor([], dtype=torch.long)
            else:
                assert '>>' not in seq, f'>> in sequence without with_product=true: {seq}'
                reactant_seq_id, original_len = self._tokenize_smiles(seq)
                product_id = torch.tensor([], dtype=torch.long)
        else:
            # New format: separate reactant and product columns
            if cfg.train.with_ranking_loss:
                reactant_seq_id, original_len = self._tokenize_smiles(seq)
                product_id, _ = self._tokenize_smiles(product_seq)
            else:
                if cfg.with_product:
                    joined_seq = seq + '<unk>' + product_seq
                else:
                    joined_seq = seq
                reactant_seq_id, _ = self._tokenize_smiles(joined_seq)
                _, original_len = self._tokenize_smiles(seq)
                product_id = torch.tensor([], dtype=torch.long)

        return reactant_seq_id, original_len, product_id

    def get_length_percentage(self, idx):
        return (self.src_lengths[idx] / self.full_lengths[idx]) * 100

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        reactant_id, product_id, cond_id, prop, full_length = self.processed_data[idx]

        prop_tensor = torch.tensor(
            ast.literal_eval(prop) if isinstance(prop, str) else prop
        )
        if prop_tensor.dim() == 0:
            prop_tensor = prop_tensor.unsqueeze(0)

        if self.has_conditional:
            return (reactant_id, product_id, cond_id, prop_tensor,
                    torch.tensor([full_length]), self.src_lengths[idx])
        else:
            return (reactant_id, product_id, prop_tensor,
                    torch.tensor([full_length]), self.src_lengths[idx])
