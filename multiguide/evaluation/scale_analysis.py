from dataclasses import dataclass
from itertools import product
from typing import List, Tuple, Optional, Dict
import ast
import torch
import numpy as np
import pandas as pd
import os
import argparse
import yaml
import torch.nn.functional as F
import onmt.decoders.ensemble
from onmt.translate.translator import GeneratorLM
from onmt.constants import ModelTask
from syntheseus.reaction_prediction.utils.inference import (
    get_unique_file_in_dir,
)
from multiguide.helpers import PROJECT_ROOT
from multiguide.onmt.guided_translator import TranslatorClassifierGuided
from multiguide.dataset.helpers import get_vocab_from_trained_model
from multiguide.dataset.helpers import augment_with_rootaligned_data
from multiguide.property.property_predictor import PropertyPredictor
from multiguide.dataset.helpers import BatchedStepInfo

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@dataclass
class ScaleAnalysisOneStep:
    """Analysis of scale thresholds for a single step."""
    step: int
    partial_seq: Tuple[str, ...]
    correct_token: str
    
    # Scale thresholds
    min_scale: Optional[float]  # None if never enters beam
    max_scale: Optional[float]  # None if stays in beam for all scales (up to max tested)
    
    # For context
    unguided_rank: int
    classifier_rank: int  # Rank by classifier score alone
    combined_rank: int
    in_unguided_beam: bool
    in_guided_beam: bool

    @property
    def scale_range(self) -> Optional[Tuple[float, float]]:
        if self.min_scale is None:
            return None
        return (self.min_scale, self.max_scale if self.max_scale else float('inf'))
    
    @property
    def needs_guidance(self) -> bool:
        return not self.in_unguided_beam
    
    @property
    def guidance_helps(self) -> bool:
        return self.min_scale is not None
 
def get_scale_results_aggregated_per_product_one_step(results_by_product: Dict[int, List[ScaleAnalysisOneStep]]) -> Dict[int, Dict[str, int]]:
    """Get aggregated scale results per product."""
    aggregates_per_product = {
        'product_idx': [], 
        'solved_by_unguided': [], 
        'solved_by_guided': [], 
        'steps_saved_by_guidance': [], 
        'steps_unsolved': [], 
        'max_min_scale': [], 
        'min_scales': [],
        'max_scales': []
    }
    for product_idx, results in results_by_product.items():
        aggregates_per_product['product_idx'].append(product_idx)
        aggregates_per_product['solved_by_unguided'].append(
            all([step_analysis.in_unguided_beam for step_analysis in results])
        )
        aggregates_per_product['solved_by_guided'].append(
            all([step_analysis.in_guided_beam for step_analysis in results])
        )
        aggregates_per_product['steps_saved_by_guidance'].append(
            [step_analysis.step for step_analysis in results if step_analysis.in_guided_beam and not step_analysis.in_unguided_beam]
        )
        aggregates_per_product['steps_unsolved'].append(
            [step_analysis.step for step_analysis in results if not step_analysis.in_guided_beam] # implicitly includes not present in unguided beam
        )
        aggregates_per_product['max_min_scale'].append(
            max(step_analysis.min_scale for step_analysis in results if step_analysis.min_scale is not None)
        )
        aggregates_per_product['min_scales'].append(
            [step_analysis.min_scale for step_analysis in results]
        )
        aggregates_per_product['max_scales'].append(
            [step_analysis.max_scale for step_analysis in results]
        )
    return aggregates_per_product

def get_rank_one_step(probs, token_id):
    sorted_indices = torch.argsort(probs, descending=True).tolist()
    if isinstance(sorted_indices, int):
        sorted_indices = [sorted_indices]
    return sorted_indices.index(token_id)

def find_scale_thresholds_one_step(
    unguided_logprobs: torch.Tensor,  # (vocab_size,)
    classifier_logprobs: torch.Tensor,  # (vocab_size,)
    correct_token_id: int,
    beam_size: int,
    max_range_scale: float = 20.0,
    resolution: int = 100
) -> Tuple[Optional[float], Optional[float]]:
    """
    Find min and max scale where correct token is in beam.
    
    Returns (min_scale, max_scale) where:
    - min_scale: smallest scale where token enters beam (None if never)
    - max_scale: largest scale where token stays in beam (None if no upper bound found)
    """
    unguided = unguided_logprobs.squeeze()
    classifier = classifier_logprobs.squeeze()
    scales = np.linspace(0., max_range_scale, resolution)
    in_beam = []
    # NOTE: this works because it assumes starting from scale 0
    for scale in scales:
        if scale>0:
            combined = unguided + scale * classifier
            # renormalize
            log_sum = torch.logsumexp(combined, dim=-1, keepdim=True)
            normalized_log_probs = combined - log_sum
            combined_log_probs = torch.nan_to_num(normalized_log_probs, -float('inf'))
        else:
            combined_log_probs = unguided
        top_k_indices = torch.topk(combined_log_probs, beam_size).indices.tolist()
        in_beam.append(correct_token_id in top_k_indices)
    in_beam = np.array(in_beam)
    # Find transitions
    if not in_beam.any():
        return None, None  # Never in beam
    if in_beam.all():
        return 0.0, None   # Always in beam
    # Find first True (entry point)
    first_true = np.argmax(in_beam)
    min_scale = scales[first_true] if first_true > 0 or in_beam[0] else None
    # Find if there's an exit point after entry
    if in_beam[first_true:].all():
        max_scale = None  # Stays in beam
    else:
        # Find first False after first True
        after_entry = in_beam[first_true:]
        first_false_after = np.argmin(after_entry)  # First False
        if first_false_after > 0:
            max_scale = scales[first_true + first_false_after - 1]
        else:
            max_scale = None
    # Handle case where token starts in beam (scale=0)
    if in_beam[0]:
        min_scale = 0.0
    return min_scale, max_scale

def get_classifier_logprobs_batched_one_step(
    property_model,
    partial_seqs: List[Tuple[str, ...]],
    cond_prod_tokens_list: List[List[str]],
    vocab: List[str],
    target_classes: List[int],
    device: torch.device,
    classifier_batch_size: int = 2048,  # tune based on GPU memory
) -> torch.Tensor:
    """
    Batched classifier logprobs for multiple partial sequences.
    
    Returns: tensor of shape (num_seqs, vocab_size)
    """
    vocab_to_id = {t: i for i, t in enumerate(vocab)}
    num_seqs = len(partial_seqs)
    vocab_size = len(vocab)
    # Build all combinations: (num_seqs * vocab_size) total sequences
    all_combos = []
    combo_lengths = []
    for partial_seq, cond_prod_tokens in zip(partial_seqs, cond_prod_tokens_list):
        for token in vocab:
            seq_ids = [vocab_to_id[t] for t in (*partial_seq, token, *cond_prod_tokens)]
            all_combos.append(torch.tensor(seq_ids))
            combo_lengths.append(len(seq_ids))
    # Pad to max length for batching
    # max_len = max(combo_lengths)
    # padded_combos = []
    # for seq_ids in all_combos:
    #     # Pad with 0 (or a dedicated pad token id if you have one)
    #     padded = seq_ids + [0] * (max_len - len(seq_ids))
    #     padded_combos.append(padded)
    # all_combos_tensor = torch.tensor(padded_combos, device=device)  # (num_seqs * vocab_size, max_len)
    # TODO: check how padding works when training the classifier
    all_combos_tensor = torch.nn.utils.rnn.pad_sequence(all_combos,
                                                        batch_first=True,
                                                        padding_value=vocab.index('<blank>'))
    # Process in sub-batches to avoid OOM
    all_preds = []
    for i in range(0, len(all_combos_tensor), classifier_batch_size):
        batch = all_combos_tensor[i:i+classifier_batch_size]
        with torch.no_grad():
            batch = batch.to(device)
            preds = property_model(batch)  # (sub_batch, num_classes)
        all_preds.append(preds)
    all_preds = torch.cat(all_preds, dim=0)  # (num_seqs * vocab_size, num_classes)
    # Reshape to (num_seqs, vocab_size, num_classes)
    all_preds = all_preds.view(num_seqs, vocab_size, -1)
    # Extract the target class for each sequence
    # target_classes is a list of length num_seqs
    target_classes_tensor = torch.tensor(target_classes, device=device)
    # Gather the logprobs for each sequence's target class
    # Result shape: (num_seqs, vocab_size)
    result = all_preds[
        torch.arange(num_seqs, device=device)[:,None],
        torch.arange(vocab_size, device=device)[None,:],
        target_classes_tensor[:,None].expand(-1, vocab_size)
    ]
    return result

def get_unguided_logprobs_batched_one_step(
    translator,
    product_batches: List[List[bytes]],
    partial_seqs: List[Tuple[str, ...]],
) -> torch.Tensor:
    """
    Batched unguided logprobs. 
    
    Returns: tensor of shape (num_seqs, vocab_size)
    """
    #all_logprobs = []
    # The translator might support true batching - check its API
    # For now, assuming we need to call it per-sequence but could batch
    # sequences with the same product together
    # Group by product to potentially batch
    #for product_batch, partial_seq in zip(product_batches, partial_seqs):
        # preds, _ = translator.debug_translate_with_prefix(
        #     src=product_batch,
        #     prefix_tokens=list(partial_seq),
        #     batch_size=100000,
        #     batch_type="tokens",
        #     attn_debug=False
        # )
        # all_logprobs.append(preds[:1, :])  # (1, vocab_size)
    
    all_logprobs, _ = translator.debug_translate_with_prefix(
        src=product_batches,
        prefix_tokens=partial_seqs,
        batch_size=100000,
        batch_type="tokens",
        attn_debug=False,
        one_step=True
    )
    batch_size = len(product_batches)
    beam_size = all_logprobs.shape[0]//batch_size
    #all_logprobs.append(preds[:1, :])  # (1, vocab_size)
    return all_logprobs.reshape(batch_size, beam_size, -1)[:,0,:] # return only the first beam for each sequence

def analyze_scales_batched_one_step(
    translator,
    property_model,
    vocab: List[str],
    all_steps: List[BatchedStepInfo],
    beam_size: int = 10,
    max_range_scale: float = 100.0,
    resolution: int = 100,
    batch_size: int = 64,
) -> Dict[int, List[ScaleAnalysisOneStep]]:
    """Process all steps in batches, return results grouped by product."""
    vocab_to_id = {t: i for i, t in enumerate(vocab)}
    results_by_product: Dict[int, List[ScaleAnalysisOneStep]] = {}
    # Process in batches
    for batch_start in range(0, len(all_steps), batch_size):
        batch_end = min(batch_start + batch_size, len(all_steps))
        batch = all_steps[batch_start:batch_end]
        # Extract batch inputs
        product_batches = [s.product_batch for s in batch]
        partial_seqs = [s.partial_seq for s in batch]
        cond_prod_tokens_list = [s.cond_prod_tokens for s in batch]
        target_classes = [s.target_class for s in batch]
        max_min_scales = [s.max_min_scale for s in batch]
        # Batched forward passes
        unguided_logprobs = get_unguided_logprobs_batched_one_step(
            translator, product_batches, partial_seqs[0]
        )  # (batch_size, vocab_size)
        classifier_logprobs = get_classifier_logprobs_batched_one_step(
            property_model, partial_seqs, cond_prod_tokens_list, vocab, target_classes, device
        )  # (batch_size, vocab_size)
        # Post-process each step (this is cheap, no GPU needed)
        for i, step_info in enumerate(batch):
            correct_id = vocab_to_id[step_info.correct_token]
            unguided = unguided_logprobs[i]
            classifier = classifier_logprobs[i]
            max_min_scale = max_min_scales[i]
            # Find thresholds
            print(f"max_min_scale: {max_min_scale}")
            if max_min_scale is None:
                min_scale, max_scale = find_scale_thresholds_one_step(
                    unguided, classifier, correct_id, beam_size, max_range_scale, resolution
                )
            else:
                min_scale, max_scale = max_min_scale, None
            # Compute ranks
            unguided_rank = get_rank_one_step(torch.softmax(unguided, dim=-1), correct_id)
            classifier_rank = get_rank_one_step(torch.softmax(classifier, dim=-1), correct_id)
            if min_scale is not None:
                combined = unguided + min_scale * classifier
                # TODO: renormalize
                log_sum = torch.logsumexp(combined, dim=-1, keepdim=True)
                normalized_log_probs = combined - log_sum
                combined_log_probs = torch.nan_to_num(normalized_log_probs, -float('inf'))
                combined_rank = get_rank_one_step(torch.softmax(combined_log_probs, dim=-1), correct_id)
            else:
                combined_rank = None
            analysis = ScaleAnalysisOneStep(
                step=step_info.step,
                partial_seq=step_info.partial_seq,
                correct_token=step_info.correct_token,
                min_scale=min_scale,
                max_scale=max_scale,
                unguided_rank=unguided_rank,
                classifier_rank=classifier_rank,
                combined_rank=combined_rank,
                in_unguided_beam=unguided_rank < beam_size,
                in_guided_beam=combined_rank < beam_size if combined_rank is not None else None
            )
            if step_info.prod_idx not in results_by_product:
                results_by_product[step_info.prod_idx] = []
            results_by_product[step_info.prod_idx].append(analysis)
    aggregates_per_product = get_scale_results_aggregated_per_product_one_step(results_by_product)
    return aggregates_per_product, results_by_product

def find_scale_thresholds(
    unguided_logprobs: torch.Tensor,  # (vocab_size,)
    cum_scores: torch.Tensor,  # (beam_size,)
    classifier_logprobs: torch.Tensor,  # (vocab_size,)
    correct_token_id: int,
    beam_size: int,
    max_range_scale: float = 20.0,
    resolution: int = 100,
    vocab_size: int = 72,
    gt_beam_idx: int = None,
    step_idx: int = None
) -> Tuple[Optional[float], Optional[float]]:
    """
    Find min and max scale where correct token is in beam.
    
    Returns (min_scale, max_scale) where:
    - min_scale: smallest scale where token enters beam (None if never)
    - max_scale: largest scale where token stays in beam (None if no upper bound found)
    """
    scales = np.linspace(0., max_range_scale, resolution)
    # The flat index we're looking for: gt_beam_idx * vocab_size + correct_token_id
    target_flat_idx = gt_beam_idx * vocab_size + correct_token_id
    all_ranks = []
    all_guided_combined_log_probs = []
    for scale in scales:
        combined = unguided_logprobs + scale * classifier_logprobs
        # Always normalize (it's a no-op when scale=0 if unguided is already normalized)
        log_sum = torch.logsumexp(combined, dim=-1, keepdim=True)
        normalized_log_probs = combined - log_sum
        combined_log_probs = torch.nan_to_num(normalized_log_probs, -float('inf'))
        combined_log_probs = cum_scores.unsqueeze(1) + combined_log_probs
        if step_idx==0: combined_log_probs = combined_log_probs[:1,...]
        # Get sorted indices (descending by score)
        sorted_flat_indices = torch.argsort(combined_log_probs.flatten(), descending=True)
        # Find rank of ground truth (0-indexed, lower is better)
        rank_list = sorted_flat_indices.tolist()
        if target_flat_idx in rank_list:
            rank = rank_list.index(target_flat_idx)
        else:
            rank = len(rank_list)  # Should not happen, but safety
        all_ranks.append((scale, rank))
        all_guided_combined_log_probs.append(combined_log_probs)
    # Find scale with best (lowest) rank
    best_scale, best_rank = min(all_ranks, key=lambda x: x[1])
    rank_and_lowest_scale = sorted(all_ranks, key=lambda x: x[0])[0]
    worst_scale_and_rank = max(all_ranks, key=lambda x: x[1])
    best_guided_combined_log_probs = all_guided_combined_log_probs[all_ranks.index((best_scale, best_rank))]
    return best_scale, best_rank, rank_and_lowest_scale, worst_scale_and_rank, best_guided_combined_log_probs

def get_batch_for_scale_analysis(config):
    '''
    Get the batch for scale analysis.
    '''
    path_to_data = os.path.join(
        PROJECT_ROOT,
        'data', 
        config.classifier_guidance.dataset.data_dir,
        config.classifier_guidance.dataset.subset
    )
    df = pd.read_csv(path_to_data)
    # processing chunks in parallel
    print(f'Size of df: {len(df)}')
    print(f'Start index: {config.classifier_guidance.dataset.start_idx}')
    print(f'End index: {config.classifier_guidance.dataset.end_idx}')
    df = df.iloc[config.classifier_guidance.dataset.start_idx:config.classifier_guidance.dataset.end_idx]
    if config.classifier_guidance.dataset.data_dir == 'uspto_190/processed' \
        and config.classifier_guidance.dataset.subset == 'solved_by_graph2edits_and_not_rsmiles_tg_rxn.csv':
        products = df['product_smi'].tolist()
        true_reactants = df['true_reactants'].tolist()
        target_classes = df['target_class'].tolist()
        if 'max_min_scale' in df.columns:
            max_min_scales = df['max_min_scale'].tolist()
        else:
            max_min_scales = [None] * len(df)
    else:
        if config.classifier_guidance.dataset.augment_with_rootaligned_data and config.classifier_guidance.dataset.augmentation > 0:
            print(f'Augmenting with rootaligned data for {config.classifier_guidance.dataset.augmentation} steps')
            products = []
            true_reactants = []
            target_classes = []
            max_min_scales = []
            for row in df.itertuples():
                product = ast.literal_eval(row.rxn_insight_info)['MAPPED_REACTION'].split('>>')[-1]
                reactant = ast.literal_eval(row.rxn_insight_info)['MAPPED_REACTION'].split('>>')[0]
                results = augment_with_rootaligned_data(product, reactant, config.classifier_guidance.dataset.augmentation, root_aligned=True)
                products.extend(results['src_data'])
                true_reactants.extend(results['tgt_data'])
                target_classes.extend([row.reaction_type] * config.classifier_guidance.dataset.augmentation)
                if 'max_min_scale' in df.columns:
                    max_min_scales.extend([row.max_min_scale] * config.classifier_guidance.dataset.augmentation)
                else:
                    max_min_scales.extend([None] * config.classifier_guidance.dataset.augmentation)
        else:
            products = df['sorted_cano_products'].tolist()
            true_reactants = df['sorted_cano_reactants'].tolist()
            target_classes = df['reaction_type'].tolist()
            if 'max_min_scale' in df.columns:
                max_min_scales = df['max_min_scale'].tolist()
            else:
                max_min_scales = [None] * len(df)
    return products, true_reactants, target_classes, max_min_scales
       
@dataclass
class ScaleAnalysis:
    """Analysis of scale thresholds for a single step."""
    step: int
    partial_seq: Tuple[str, ...]
    next_partial_seq: List[str]
    correct_token: str
    correct_token_id: int
    gt_beam_idx: int
    target_class: List[int]
    classifier_probs: torch.Tensor

    # Scale thresholds
    best_scale_and_rank: Optional[Tuple[float, int]]  # None if never enters beam
    rank_and_lowest_scale: Optional[int]  # None if stays in beam for all scales (up to max tested)
    worst_scale_and_rank: Optional[Tuple[int, float]]  # None if stays in beam for all scales (up to max tested)

    # For context
    unguided_rank: int
    classifier_rank: int  # Rank by classifier score alone
    in_unguided_beam: bool
    in_guided_beam: bool

    # this step's predictions
    beam_indices: List[int]
    token_indices: List[int]

    @property
    def scale_range(self) -> Optional[Tuple[float, float]]:
        if self.min_scale is None:
            return None
        return (self.min_scale, self.max_scale if self.max_scale else float('inf'))
    
    @property
    def needs_guidance(self) -> bool:
        return not self.in_unguided_beam
    
    @property
    def guidance_helps(self) -> bool:
        return self.min_scale is not None

def get_classifier_logprobs_batched(
    property_model,
    partial_seqs: List[Tuple[str, ...]],
    cond_prod_tokens_list: List[List[str]],
    vocab: List[str],
    target_classes: List[int],
    device: torch.device,
    classifier_batch_size: int = 2048,  # tune based on GPU memory
) -> torch.Tensor:
    """
    Batched classifier logprobs for multiple partial sequences.
    
    Returns: tensor of shape (num_seqs, vocab_size)
    """
    vocab_to_id = {t: i for i, t in enumerate(vocab)}
    num_seqs = len(partial_seqs)
    vocab_size = len(vocab)
    # Build all combinations: (num_seqs * vocab_size) total sequences
    all_combos = []
    combo_lengths = []
    for partial_seq, cond_prod_tokens in zip(partial_seqs, cond_prod_tokens_list):
        for token in vocab:
            seq_ids = [vocab_to_id[t] for t in (*partial_seq, token, *cond_prod_tokens)]
            all_combos.append(torch.tensor(seq_ids))
            combo_lengths.append(len(seq_ids))
    all_combos_tensor = torch.nn.utils.rnn.pad_sequence(all_combos,
                                                        batch_first=True,
                                                        padding_value=vocab.index('<blank>'))
    # Process in sub-batches to avoid OOM
    all_preds = []
    for i in range(0, len(all_combos_tensor), classifier_batch_size):
        batch = all_combos_tensor[i:i+classifier_batch_size]
        with torch.no_grad():
            batch = batch.to(device)
            preds = property_model(batch)  # (sub_batch, num_classes)
        all_preds.append(preds)
    all_preds = torch.cat(all_preds, dim=0)  # (num_seqs * vocab_size, num_classes)
    # Reshape to (num_seqs, vocab_size, num_classes)
    all_preds = all_preds.view(num_seqs, vocab_size, -1)
    # need this to turn the logits into log probabilities
    all_preds = F.log_softmax(all_preds, dim=-1)
    all_probs = F.softmax(all_preds, dim=-1)
    # Extract the target class for each sequence
    # target_classes is a list of length num_seqs
    target_classes_tensor = torch.tensor(target_classes, device=device)
    # Gather the logprobs for each sequence's target class
    # Result shape: (num_seqs, vocab_size)
    result = all_preds[
        torch.arange(num_seqs, device=device)[:,None],
        torch.arange(vocab_size, device=device)[None,:],
        target_classes_tensor[:,None].expand(-1, vocab_size)
    ]
    return result, all_probs

def get_unguided_logprobs_batched(
    translator,
    product_batches: List[List[bytes]],
    partial_seqs: List[Tuple[str, ...]],
) -> torch.Tensor:
    """
    Batched unguided logprobs. 
    
    Returns: tensor of shape (num_seqs, vocab_size)
    """
    all_logprobs, _ = translator.debug_translate_with_prefix(
        src=product_batches,
        prefix_tokens=partial_seqs,
        batch_size=100000,
        batch_type="tokens",
        attn_debug=False
    )
    return all_logprobs

def beam_to_seq_tokens(partial_seq: List[int], beam_size: int) -> List[List[str]]:
    '''
    Convert beam indices and token indices to list of sequence tokens.
    '''
    classifier_partial_seqs = {i: [] for i in range(beam_size)}
    for step in partial_seq:
        for j, t in enumerate(step):
            classifier_partial_seqs[j].append(t)
    return list(classifier_partial_seqs.values())

def get_next_tokens(
    combined_log_probs: torch.Tensor,
    beam_size: int,
    vocab_size: int,
) -> Tuple[torch.Tensor, List[int], List[int]]:
    '''
    Get the next tokens for the beam.
    '''
    # if step_idx == 0:
    #     # Only one hypothesis at start, expand to beam_size
    #     top_k = torch.topk(combined_log_probs.flatten(), beam_size)
    #     cum_scores = top_k.values
    #     token_indices = top_k.indices  # No need for // and % since beam_size=1
    #     beam_indices = torch.zeros_like(token_indices).tolist()
    # else:
    #     cum_scores = combined_log_probs.reshape(-1).sort(dim=-1, descending=True)[0][:beam_size]
    #     next_token_ids = combined_log_probs.reshape(-1).sort(dim=-1, descending=True)[1][:beam_size]
    #     beam_indices = next_token_ids // vocab_size
    #     token_indices = next_token_ids % vocab_size
    top_k = torch.topk(combined_log_probs.flatten(), beam_size)
    cum_scores = top_k.values
    token_and_beam_indices = top_k.indices  # No need for // and % since beam_size=1
    beam_indices = token_and_beam_indices // vocab_size
    token_indices = token_and_beam_indices % vocab_size
    return cum_scores, token_indices, beam_indices

def log_step_info(
    step_info: BatchedStepInfo,
    unguided_combined_log_probs: torch.Tensor,
    classifier_probs: torch.Tensor,
    target_class: List[int],
    correct_id: int,
    gt_beam_idx: int,
    beam_size: int,
    next_partial_seq: List[List[str]],
    token_indices: List[int],
    beam_indices: List[int],
    best_scale: float = -1,
    best_rank: int = -1,
    rank_and_lowest_scale: Tuple[int, float] = (-1, -1),
    worst_scale_and_rank: Tuple[int, float] = (-1, -1),
    guided_combined_log_probs: torch.Tensor = None
) -> Dict[int, List[ScaleAnalysis]]:
    '''
        Update the results by product.
    '''
    unguided_rank = get_rank(unguided_combined_log_probs, correct_id, gt_beam_idx)
    if guided_combined_log_probs is not None:
        guided_rank = get_rank(guided_combined_log_probs, correct_id, gt_beam_idx)
        assert guided_rank==best_rank, f'guided_rank: {guided_rank} != best_rank: {best_rank}'
    else:
        guided_rank = unguided_rank
    analysis = ScaleAnalysis(
        step=step_info.step,
        gt_beam_idx=gt_beam_idx,
        classifier_probs=classifier_probs,
        target_class=target_class,
        correct_token_id=correct_id,
        partial_seq=step_info.partial_seq,
        next_partial_seq=next_partial_seq[-1],
        correct_token=step_info.correct_token,
        best_scale_and_rank=(best_scale, best_rank),
        rank_and_lowest_scale=rank_and_lowest_scale,
        worst_scale_and_rank=worst_scale_and_rank,
        unguided_rank=unguided_rank,
        classifier_rank=guided_rank,
        in_unguided_beam=unguided_rank < beam_size,
        in_guided_beam=guided_rank < beam_size,
        beam_indices=beam_indices,
        token_indices=token_indices,
    )
    return analysis

def update_next_partial_seq(
    curr_partial_seq: List[List[str]],
    token_indices: List[int],
    beam_indices: List[int],
    vocab: List[str]
) -> List[List[str]]:
    '''
    Update the next partial sequence.
    '''
    prev_partial_seq = [[seq[i] for i in beam_indices] for seq in curr_partial_seq]
    next_partial_seq = [*prev_partial_seq, [vocab[i] for i in token_indices]]
    return next_partial_seq

def update_gt_beam_idx(
    prev_beam_idx: int,
    correct_id: int,
    token_indices: List[int],
    beam_indices: List[int],
) -> int:
    '''
    Update the gt beam index.
    '''
    new_gt_beam_idx = None
    for i, token_idx in enumerate(token_indices):
        if token_idx == correct_id and beam_indices[i] == prev_beam_idx:
            new_gt_beam_idx = i
            break
    return new_gt_beam_idx

def compute_gt_beam_idx_from_seq(
    next_partial_seq: List[List[str]],
    beam_size: int,
    correct_tokens_so_far: BatchedStepInfo,
) -> int:
    '''
    Update the gt beam index.
    '''
    # track the gt beam
    gt_beam_idx = None
    next_partial_seq_formatted = beam_to_seq_tokens(next_partial_seq, beam_size)
    for i, seq in enumerate(next_partial_seq_formatted):
        if seq == correct_tokens_so_far:
            gt_beam_idx = i
            break
    return gt_beam_idx

def analyze_scales_unguided(
    translator,
    property_model,
    vocab: List[str],
    all_steps: List[str],
    beam_size: int = 10,
    max_range_scale: float = 100.0,
    resolution: int = 100,
) -> Dict[int, List[ScaleAnalysis]]:
    """Process all steps in batches, return results grouped by product."""
    vocab_to_id = {t: i for i, t in enumerate(vocab)}
    results_by_product: Dict[int, List[ScaleAnalysis]] = {}
    cum_scores = torch.zeros(beam_size, device=device)
    gt_beam_idx = 0
    full_length = len(all_steps)
    failed_partial_seq = {}
    successful_partial_seq = []
    # num of steps from ground truth?
    for step_idx, step_info in enumerate(all_steps):
        print('-'*100)
        print(f'step_idx: {step_idx}')
        unguided_logprobs = get_unguided_logprobs_batched(
            translator, step_info.product_batch, step_info.partial_seq
        )  # (batch_size, vocab_size)
        correct_id = vocab_to_id[step_info.correct_token]
        print(f'step_info.correct_token: {step_info.correct_token}')
        print(f'correct_id: {correct_id}')
        # compute the combined log probabilities
        combined_log_probs = unguided_logprobs + cum_scores.unsqueeze(1)
        if step_idx == 0: combined_log_probs = combined_log_probs[:1,...]
        # get the next tokens and beam indices
        cum_scores, token_indices, beam_indices = get_next_tokens(
            combined_log_probs=combined_log_probs,
            beam_size=beam_size,
            vocab_size=len(vocab)
        )
        print(f'token_indices: {token_indices}')
        print(f'beam_indices: {beam_indices}')
        # update the beams we're tracking with the next tokens
        next_partial_seq = update_next_partial_seq(
            curr_partial_seq=step_info.partial_seq,
            token_indices=token_indices,
            beam_indices=beam_indices,
            vocab=vocab
        )
        print(f'next_partial_seq[-1]: {next_partial_seq[-1]}')
        if step_idx < len(all_steps) - 1:
            all_steps[step_idx + 1].partial_seq = next_partial_seq
        # logging beam search info:
        analysis = log_step_info(
            step_info=step_info,
            unguided_combined_log_probs=combined_log_probs,
            correct_id=correct_id,
            gt_beam_idx=gt_beam_idx,
            next_partial_seq=next_partial_seq,
            beam_size=beam_size,
            token_indices=token_indices,
            beam_indices=beam_indices,
            classifier_probs=None,
            target_class=step_info.target_class,
        )
        print(f'analysis: {analysis}')
        if step_info.prod_idx not in results_by_product:
            results_by_product[step_info.prod_idx] = []
        results_by_product[step_info.prod_idx].append(analysis)
        # for this analysis we also care about tracking the correct tokens in the beam
        # so we compute the new rank of the gt beam index
        gt_beam_idx = update_gt_beam_idx(
            prev_beam_idx=gt_beam_idx,
            correct_id=correct_id,
            token_indices=token_indices,
            beam_indices=beam_indices
        )
        print(f'gt_beam_idx: {gt_beam_idx}')
        # sanity check: the gt beam index computed from the sequence so far should match the gt beam index tracked
        gt_beam_idx_seq = compute_gt_beam_idx_from_seq(
            next_partial_seq=next_partial_seq,
            beam_size=beam_size,
            correct_tokens_so_far=step_info.correct_tokens_so_far
        )
        print(f'gt_beam_idx_seq: {gt_beam_idx_seq}')
        assert gt_beam_idx == gt_beam_idx_seq, f'gt_beam_idx: {gt_beam_idx} != gt_beam_idx_seq: {gt_beam_idx_seq} at step {step_idx + 1}'
        # if cannot find gt beam idx, stop generation
        if gt_beam_idx is None:
            print(f'Error: gt beam index fell out of beam at {step_idx + 1}')
            reactant_seq = beam_to_seq_tokens(
                step_info.partial_seq, beam_size
            )
            failed_partial_seq = {
                'reactant': ''.join(reactant_seq[analysis.gt_beam_idx])+step_info.correct_token,
                'product': ''.join(step_info.product_batch[0].decode('utf-8').split(' ')).strip(),
                'property': step_info.target_class[analysis.gt_beam_idx],
                'full_length': full_length,
                'completion_ratio': len(reactant_seq[analysis.gt_beam_idx]) / full_length
            }
            break
        reactant_seq = beam_to_seq_tokens(
            step_info.partial_seq, beam_size
        )
        successful_partial_seq.append({
            'reactant': ''.join(reactant_seq[analysis.gt_beam_idx])+step_info.correct_token,
            'product': ''.join(step_info.product_batch[0].decode('utf-8').split(' ')).strip(),
            'property': step_info.target_class[analysis.gt_beam_idx],
            'full_length': full_length,
            'completion_ratio': len(reactant_seq[analysis.gt_beam_idx]) / full_length
        })
    aggregates_per_product = get_scale_results_aggregated_per_product(results_by_product)
    return aggregates_per_product, results_by_product, failed_partial_seq, successful_partial_seq

def get_combined_log_probs(
    unguided_logprobs: torch.Tensor,
    cum_scores: torch.Tensor,
    best_scale: float,
    classifier_logprobs: torch.Tensor,
) -> Tuple[torch.Tensor, int, torch.Tensor]:
    if best_scale>0:
        guided_combined = unguided_logprobs + best_scale * classifier_logprobs
    else:
        guided_combined = unguided_logprobs
    log_sum = torch.logsumexp(guided_combined, dim=-1, keepdim=True)
    normalized_log_probs = guided_combined - log_sum
    guided_combined_log_probs = torch.nan_to_num(normalized_log_probs, -float('inf'))
    guided_combined_log_probs = cum_scores.unsqueeze(1) + guided_combined_log_probs
    # log the step info
    unguided_combined_log_probs = unguided_logprobs + cum_scores.unsqueeze(1)
    return guided_combined_log_probs, unguided_combined_log_probs
    
def analyze_scales_guided(
    translator,
    property_model,
    vocab: List[str],
    all_steps: List[str],
    beam_size: int = 10,
    max_range_scale: float = 100.0,
    resolution: int = 100,
) -> Dict[int, List[ScaleAnalysis]]:
    """Process all steps in batches, return results grouped by product."""
    vocab_to_id = {t: i for i, t in enumerate(vocab)}
    results_by_product: Dict[int, List[ScaleAnalysis]] = {}
    # Process in batches
    guided_cum_scores = torch.zeros(beam_size, device=device)
    gt_beam_idx = 0
    full_length = len(all_steps)
    successful_partial_seq = []
    failed_partial_seq = {}
    # num of steps from ground truth?
    for step_idx, step_info in enumerate(all_steps):
        print('-'*100)
        print(f'step_idx: {step_idx}')
        unguided_logprobs = get_unguided_logprobs_batched(
            translator, step_info.product_batch, step_info.partial_seq
        )  # (batch_size, vocab_size)
        classifier_partial_seqs = beam_to_seq_tokens(
            step_info.partial_seq, beam_size
        )
        classifier_logprobs, classifier_probs = get_classifier_logprobs_batched(
            property_model,
            classifier_partial_seqs,
            step_info.cond_prod_tokens,
            vocab,
            step_info.target_class,
            device
        )  # (batch_size, vocab_size)
        correct_id = vocab_to_id[step_info.correct_token]
        assert classifier_logprobs.shape == unguided_logprobs.shape, f'classifier_logprobs.shape: {classifier_logprobs.shape} != unguided_logprobs.shape: {unguided_logprobs.shape}'
        print(f'step_info.correct_token: {step_info.correct_token}')
        print(f'correct_id: {correct_id}')
        print(f'step_info.max_min_scale: {step_info.max_min_scale}')
        if step_info.max_min_scale is None:
            best_scale, best_rank, rank_and_lowest_scale, worst_scale_and_rank, guided_combined_log_probs = find_scale_thresholds(
                unguided_logprobs, guided_cum_scores, classifier_logprobs, correct_id, beam_size, max_range_scale,
                resolution, vocab_size=len(vocab), gt_beam_idx=gt_beam_idx, step_idx=step_idx
            )
        else:
            best_scale = step_info.max_min_scale
            target_flat_idx = gt_beam_idx * len(vocab) + correct_id
            combined = unguided_logprobs + best_scale * classifier_logprobs
            # Always normalize (it's a no-op when scale=0 if unguided is already normalized)
            log_sum = torch.logsumexp(combined, dim=-1, keepdim=True)
            normalized_log_probs = combined - log_sum
            guided_combined_log_probs = torch.nan_to_num(normalized_log_probs, -float('inf'))
            guided_combined_log_probs = guided_cum_scores.unsqueeze(1) + guided_combined_log_probs
            if step_idx==0: guided_combined_log_probs = guided_combined_log_probs[:1,...]
            # Get sorted indices (descending by score)
            sorted_flat_indices = torch.argsort(guided_combined_log_probs.flatten(), descending=True)
            # Find rank of ground truth (0-indexed, lower is better)
            rank_list = sorted_flat_indices.tolist()
            if target_flat_idx in rank_list:
                best_rank = rank_list.index(target_flat_idx)
            else:
                best_rank = len(rank_list)  # Should not happen, but safety
            rank_and_lowest_scale = (best_scale, best_rank)
            worst_scale_and_rank = (-1, -1)
        print(f'best_scale: {best_scale}')
        print(f'best_rank: {best_rank}')
        print(f'rank_and_lowest_scale: {rank_and_lowest_scale}')
        if best_scale is None:
            print(f'Error: best_scale is None or -1 for step {step_idx + 1}')
            break
        # NOTE: need to be really careful when interpreting the unguided combined logprobs in the entire beam search simulation
        # normally unguided generation would have its own next_partial_seq and cum_scores
        # here at each step (of the guided generation) we check if the correct token could have been retrieved with logprobs alone
        # so we use the guided cum_scores to compute the unguided combined logprobs
        # the results here would be different from the completely unguided generation.
        unguided_combined_log_probs = unguided_logprobs + guided_cum_scores.unsqueeze(1)
        if step_idx==0: 
            guided_combined_log_probs = guided_combined_log_probs[:1,...]
            unguided_combined_log_probs = unguided_combined_log_probs[:1,...]
        # get the next tokens and beam indices using the guided combined log probabilities
        guided_cum_scores, guided_token_indices, guided_beam_indices = get_next_tokens(
            combined_log_probs=guided_combined_log_probs,
            beam_size=beam_size,
            vocab_size=len(vocab)
        )
        print(f'guided_token_indices: {guided_token_indices}')
        print(f'guided_beam_indices: {guided_beam_indices}')
        # update the beams we're tracking with the next tokens
        next_partial_seq = update_next_partial_seq(
            curr_partial_seq=step_info.partial_seq,
            token_indices=guided_token_indices,
            beam_indices=guided_beam_indices,
            vocab=vocab
        )
        print(f'next_partial_seq[-1]: {next_partial_seq[-1]}')
        if step_idx < len(all_steps) - 1:
            all_steps[step_idx + 1].partial_seq = next_partial_seq
        analysis = log_step_info(
            step_info=step_info,
            classifier_probs=classifier_probs,
            target_class=step_info.target_class,
            unguided_combined_log_probs=unguided_combined_log_probs,
            guided_combined_log_probs=guided_combined_log_probs,
            correct_id=correct_id,
            gt_beam_idx=gt_beam_idx,
            next_partial_seq=next_partial_seq,
            beam_size=beam_size,
            token_indices=guided_token_indices,
            beam_indices=guided_beam_indices,
            best_scale=best_scale,
            best_rank=best_rank,
            worst_scale_and_rank=worst_scale_and_rank,
            rank_and_lowest_scale=rank_and_lowest_scale
        )
        print(f'analysis: {analysis}')
        if step_info.prod_idx not in results_by_product:
            results_by_product[step_info.prod_idx] = []
        results_by_product[step_info.prod_idx].append(analysis)
        # track the gt beam
        gt_beam_idx = update_gt_beam_idx(
            prev_beam_idx=gt_beam_idx,
            correct_id=correct_id,
            token_indices=guided_token_indices,
            beam_indices=guided_beam_indices
        )
        print(f'gt_beam_idx: {gt_beam_idx}')
        # sanity check: the gt beam index computed from the sequence so far should match the gt beam index tracked
        gt_beam_idx_seq = compute_gt_beam_idx_from_seq(
            next_partial_seq=next_partial_seq, 
            beam_size=beam_size, 
            correct_tokens_so_far=step_info.correct_tokens_so_far
        )
        print(f'gt_beam_idx_seq: {gt_beam_idx_seq}')
        assert gt_beam_idx == gt_beam_idx_seq, f'gt_beam_idx: {gt_beam_idx} != gt_beam_idx_seq: {gt_beam_idx_seq} at step {step_idx + 1}'
        # if cannot find gt beam idx, stop generation 
        if gt_beam_idx is None:
            print(f'Error: gt beam index fell out of beam at {step_idx + 1}')
            partial_seqs = beam_to_seq_tokens(
                step_info.partial_seq, beam_size
            )
            failed_partial_seq = {
                'product_smi': ''.join(step_info.product_batch[0].decode('utf-8').split(' ')).strip(),
                'reactant_smi': ''.join(partial_seqs[analysis.gt_beam_idx]),
                'reaction_type': step_info.target_class[analysis.gt_beam_idx],
                'full_length': full_length,
                'best_scale': best_scale,
                'best_rank': best_rank,
                'completion_ratio': len(partial_seqs[analysis.gt_beam_idx]) / full_length
            }
            break
        partial_seqs = beam_to_seq_tokens(
            step_info.partial_seq, beam_size
        )
        successful_partial_seq.append({
            'product_smi': ''.join(step_info.product_batch[0].decode('utf-8').split(' ')).strip(),
            'reactant_smi': ''.join(partial_seqs[analysis.gt_beam_idx]),
            'reaction_type': step_info.target_class[analysis.gt_beam_idx],
            'best_scale': best_scale,
            'best_rank': best_rank,
            'full_length': full_length,
            'completion_ratio': len(partial_seqs[analysis.gt_beam_idx]) / full_length
        })
    aggregates_per_product = get_scale_results_aggregated_per_product(results_by_product)
    return aggregates_per_product, results_by_product, failed_partial_seq, successful_partial_seq

def get_scale_results_aggregated_per_product(results_by_product: Dict[int, List[ScaleAnalysis]]) -> Dict[int, Dict[str, int]]:
    """Get aggregated scale results per product."""
    aggregates_per_product = {
        'product_idx': [], 
        'solved_by_unguided': [], 
        'solved_by_guided': [], 
        'steps_saved_by_guidance': [], 
        'steps_unsolved': [], 
        'max_best_scale_and_rank': [], 
        'best_scales_and_ranks': [],
        'rank_and_lowest_scale': [],
        'worst_scale_and_rank': [],
    }
    for product_idx, results in results_by_product.items():
        aggregates_per_product['product_idx'].append(product_idx)
        aggregates_per_product['solved_by_unguided'].append(
            all([step_analysis.in_unguided_beam for step_analysis in results])
        )
        aggregates_per_product['solved_by_guided'].append(
            all([step_analysis.in_guided_beam for step_analysis in results])
        )
        aggregates_per_product['steps_saved_by_guidance'].append(
            [step_analysis.step for step_analysis in results if step_analysis.in_guided_beam and not step_analysis.in_unguided_beam]
        )
        aggregates_per_product['steps_unsolved'].append(
            [step_analysis.step for step_analysis in results if not step_analysis.in_guided_beam] # implicitly includes not present in unguided beam
        )
        aggregates_per_product['max_best_scale_and_rank'].append(
            max(step_analysis.best_scale_and_rank[0] for step_analysis in results if step_analysis.best_scale_and_rank is not None)
        )
        aggregates_per_product['best_scales_and_ranks'].append(
            [step_analysis.best_scale_and_rank for step_analysis in results]
        )
        aggregates_per_product['rank_and_lowest_scale'].append(
            [step_analysis.rank_and_lowest_scale for step_analysis in results]
        )
        aggregates_per_product['worst_scale_and_rank'].append(
            [step_analysis.worst_scale_and_rank for step_analysis in results]
        )
    return aggregates_per_product

def get_rank_old(probs: torch.Tensor, token_id: int) -> int:
    """Get rank of a token (0-indexed)."""
    return torch.argsort(probs, descending=True).tolist().index(token_id)

def get_rank(probs, token_id, gt_beam_idx: int, vocab_size: int = 72):
    if gt_beam_idx is None:
        return float('inf')
    target_flat_idx = gt_beam_idx * vocab_size + token_id
    sorted_flat_indices = torch.argsort(probs.reshape(-1), descending=True)
    # Find rank of ground truth (0-indexed, lower is better)
    rank_list = sorted_flat_indices.tolist()
    if target_flat_idx in rank_list:
        rank = rank_list.index(target_flat_idx)
    else:
        rank = len(rank_list)  # Should not happen, but safety
    return rank

def get_translator(config, target_classes=None):
    # load generator and classifier
    model_dir = os.path.join(PROJECT_ROOT, 'checkpoints', 'rsmiles_50k_checkpoints')
    out_file = None
    report_score = True
    logger = None
    config_file_path = get_unique_file_in_dir(model_dir, pattern="*.yml")
    print(f'======= config_file_path: {config_file_path}')
    with open(config_file_path, "r") as f:
        opt_from_config = yaml.safe_load(f)
    opt = argparse.Namespace()
    for key, value in opt_from_config.items():
        setattr(opt, key, value)
    opt.models = [get_unique_file_in_dir(model_dir, pattern="*.pt")]
    print(f'======= opt.models: {opt.models}')
    opt.output = "/dev/null"
    print(f'========= self.device: {device}')
    opt.gpu = -1 if str(device) == "cpu" else 0
    print(f'========= opt.gpu: {opt.gpu}')
    setattr(opt, "synthon", False)
    load_test_model = (
        onmt.decoders.ensemble.load_test_model
        if len(opt.models) > 1
        else onmt.model_builder.load_test_model
    )
    fields, model, model_opt = load_test_model(opt)
    scorer = onmt.translate.GNMTGlobalScorer.from_opt(opt)
    if model_opt.model_task == ModelTask.LANGUAGE_MODEL:
        translator = GeneratorLM.from_opt(
            model,
            fields,
            opt,
            model_opt,
            global_scorer=scorer,
            out_file=out_file,
            report_align=opt.report_align,
            report_score=report_score,
            logger=logger,
        )
    else:
        # TODO: maybe add the option for no guidance too? i.e. upload onmt's original translator
        translator = TranslatorClassifierGuided.from_opt(
            model,
            fields,
            opt,
            model_opt,
            global_scorer=scorer,
            out_file=out_file,
            report_align=opt.report_align,
            report_score=report_score,
            logger=logger
        )
        translator.set_classifier_guidance_config(config, target_classes)
    return translator

def classifier_model(config, onmt_checkpoint_path, classifier_checkpoint_path):
    # define property predictor
    vocab = get_vocab_from_trained_model(onmt_checkpoint_path)
    # TODO: override this
    property_model = PropertyPredictor(
        config, 
        len(vocab), 
        output_size=config.classifier_guidance.model.num_classes
    )
    property_checkpoint = torch.load(classifier_checkpoint_path, map_location=device)
    property_model.load_state_dict(property_checkpoint['model_state_dict'])
    property_model = property_model.to(device)
    property_model.eval()
    return property_model

def get_unguided_logprobs(
    translator,
    product_batch: List[bytes], 
    partial_seq: Tuple[str, ...]
) -> torch.Tensor:
    """Get log probabilities from the base model."""
    preds, _ = translator.debug_translate_with_prefix(
        src=product_batch,
        prefix_tokens=list(partial_seq),
        batch_size=100000,
        batch_type="tokens",
        attn_debug=False
    )
    return preds[:1, :]

def get_classifier_logprobs(
    property_model,
    partial_seq: Tuple[str, ...],
    cond_prod_tokens: List[str],
    vocab: List[str],
    target_class: int
) -> torch.Tensor:
    """Get classifier log probabilities for all possible next tokens."""
    vocab_to_id = {t: i for i, t in enumerate(vocab)}
    all_combos = []
    for token in vocab:
        seq_ids = [vocab_to_id[t] for t in (*partial_seq, token, *cond_prod_tokens)]
        all_combos.append(torch.tensor(seq_ids).unsqueeze(0))
    all_combos = torch.cat(all_combos, dim=0).to(device)
    classifier_preds = property_model(all_combos)
    return classifier_preds[:,target_class]



def find_scale_thresholds_analytical(
    unguided_logprobs: torch.Tensor,
    classifier_logprobs: torch.Tensor,
    correct_token_id: int,
    beam_size: int,
) -> List[Tuple[float, int, str]]:
    """
    Analytically find all scale values where ranking changes occur.
    
    Returns list of (scale, token_id, event_type) where event_type is 'overtakes' or 'overtaken_by'.
    """
    unguided = unguided_logprobs.squeeze()
    classifier = classifier_logprobs.squeeze()
    vocab_size = len(unguided)
    c = correct_token_id
    events = []
    for t in range(vocab_size):
        if t == c:
            continue
        # Find scale where c overtakes t (or t overtakes c)
        # c + scale * c_class = t + scale * t_class
        # scale = (t - c) / (c_class - t_class)
        score_diff = unguided[t] - unguided[c]
        class_diff = classifier[c] - classifier[t]
        if abs(class_diff) < 1e-10:
            continue  # Parallel lines, never cross
        crossing_scale = (score_diff / class_diff).item()
        if crossing_scale < 0:
            continue  # Crossing in negative scale, ignore
        # Determine direction: does c overtake t, or vice versa?
        if class_diff > 0:
            events.append((crossing_scale, t, 'overtakes'))
        else:
            events.append((crossing_scale, t, 'overtaken_by'))
    return sorted(events, key=lambda x: x[0])

def analyze_scale_for_step(
    translator,
    property_model,
    vocab: List[str],
    partial_seq: Tuple[str, ...],
    correct_token: str,
    product_batch: List[bytes],
    cond_prod_tokens: List[str],
    target_class: int,
    step: int,
    beam_size: int,
    max_range_scale: float = 20.0,
    resolution: int = 10
) -> ScaleAnalysis:
    """Analyze scale thresholds for a single step."""
    vocab_to_id = {t: i for i, t in enumerate(vocab)}
    correct_id = vocab_to_id[correct_token]
    # Get logprobs (reusing your existing functions)
    unguided_logprobs = get_unguided_logprobs(translator, product_batch, partial_seq)
    classifier_logprobs = get_classifier_logprobs(
        property_model, partial_seq, cond_prod_tokens, vocab, target_class
    )
    unguided = unguided_logprobs.squeeze()
    classifier = classifier_logprobs.squeeze()
    # Find thresholds
    min_scale, max_scale = find_scale_thresholds(
        unguided, classifier, correct_id, beam_size, max_range_scale, resolution
    )
    # Context info
    unguided_rank = get_rank(torch.softmax(unguided, dim=-1), correct_id)
    classifier_rank = get_rank(torch.softmax(classifier, dim=-1), correct_id)
    if min_scale is not None:
        combined = unguided + min_scale * classifier
        combined_rank = get_rank(torch.softmax(combined, dim=-1), correct_id)
    else:
        combined_rank = None
    in_unguided_beam = unguided_rank < beam_size
    return ScaleAnalysis(
        step=step,
        partial_seq=partial_seq,
        correct_token=correct_token,
        min_scale=min_scale,
        max_scale=max_scale,
        unguided_rank=unguided_rank,
        classifier_rank=classifier_rank,
        combined_rank=combined_rank,
        in_unguided_beam=in_unguided_beam,
    )

def analyze_scales_for_sequence(
    translator,
    property_model,
    vocab: List[str],
    seq_to_correct_token: Dict[Tuple[str, ...], str],
    cond_prod_tokens: List[str],
    target_class: int,
    beam_size: int,
    max_range_scale: float = 200.0,
    resolution: int = 100
) -> List[ScaleAnalysis]:
    """Get scale thresholds for all steps in a sequence."""
    product_batch = [bytes(' '.join(cond_prod_tokens) + "\n", "utf-8")]
    return [
        analyze_scale_for_step(
            translator, property_model, vocab,
            partial_seq, correct_token, product_batch,
            cond_prod_tokens, target_class, step, beam_size, max_range_scale, resolution
        )
        for step, (partial_seq, correct_token) in enumerate(seq_to_correct_token.items())
    ]


def scales_to_dataframe(
    all_analyses: List[List[ScaleAnalysis]],  # List of sequences, each a list of steps
    sample_ids: List[str] = None
) -> pd.DataFrame:
    """Convert scale analyses to DataFrame for analysis."""
    rows = []
    for seq_idx, seq_analyses in enumerate(all_analyses):
        sample_id = sample_ids[seq_idx] if sample_ids else str(seq_idx)
        for analysis in seq_analyses:
            rows.append({
                "sample_id": sample_id,
                "step": analysis.step,
                "correct_token": analysis.correct_token,
                "min_scale": analysis.min_scale,
                "max_scale": analysis.max_scale,
                "unguided_rank": analysis.unguided_rank,
                "classifier_rank": analysis.classifier_rank,
                "in_unguided_beam": analysis.in_unguided_beam,
                "needs_guidance": analysis.needs_guidance,
                "guidance_helps": analysis.guidance_helps,
            })
    return pd.DataFrame(rows)
