import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
import math
import os
import pandas as pd
import time
import torch.nn as nn
import wandb
import yaml
import argparse
from collections import defaultdict
from torch.utils.data import DataLoader
from functools import partial
from omegaconf import OmegaConf
from typing import List
from onmt.translate.translator import build_translator
from onmt.utils.parse import ArgumentParser
import numpy as np
import random

from multiguide.dataset.molecule_dataset import MoleculeDataset
from multiguide.training.bucket_batch_ddp_sampler import DistributedBucketBatchSampler
from multiguide.training.curriculum_bucket_batch_sampler import CurriculumBucketBatchSampler
from multiguide.property.metrics import compute_picp, compute_miw,\
                                        uncertainty_calibration_plot, \
                                        analyze_uncertainty_by_length, \
                                        expected_calibration_error, \
                                        calculate_ece
from multiguide.dataset.helpers import classifier_data_to_int, simplify_expression, get_vocab_from_trained_model, smi_tokenizer
from multiguide.property.property_predictor import PropertyPredictor
from multiguide.property.encoderdecoder_classifier import EncoderDecoderClassifier
from multiguide.helpers import PROJECT_ROOT
from multiguide.onmt.guided_translator import build_classifier_guided_translator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_property_predictor(config, return_checkpoint=False):
    vocab = get_vocab_from_trained_model(config.classifier_guidance.onmt_checkpoint_path)
    property_predictor = PropertyPredictor(config, len(vocab))
    checkpoint_path = os.path.join(PROJECT_ROOT,
                                   'checkpoints',
                                   config.classifier_guidance.checkpoint_path)
    print(f'======= loading property checkpoint from {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    property_predictor.load_state_dict(checkpoint['model_state_dict'])
    property_predictor = property_predictor.to(device)
    if return_checkpoint:
        return property_predictor, checkpoint
    return property_predictor

def _pad_sequences(sequences, pad_idx):
    """Pad a list of 1D tensors to the same length."""
    max_len = max(len(s) for s in sequences) if sequences else 0
    if max_len == 0:
        return torch.zeros(len(sequences), 0, dtype=torch.long)
    padded = torch.full((len(sequences), max_len), pad_idx, dtype=torch.long)
    for i, seq in enumerate(sequences):
        if len(seq) > 0:
            padded[i, :len(seq)] = seq
    return padded

# Define collate function outside of any other function to make it pickable
def collate_fn(batch, pad_idx):
    """
    Collate function that handles both 5-element (reaction_type) and
    6-element (tanimoto with conditional) batches.
    """
    has_conditional = len(batch[0]) == 6
    if has_conditional:
        reactants, products, conditionals, props, full_lens, src_lens = zip(*batch)
    else:
        reactants, products, props, full_lens, src_lens = zip(*batch)
        conditionals = None
    # Pad sequences
    reactant_batch = _pad_sequences(reactants, pad_idx)
    product_batch = _pad_sequences(products, pad_idx)
    value_batch = torch.stack(props)
    full_length_batch = torch.stack(full_lens)
    tgt_length_batch = torch.tensor(src_lens, dtype=torch.long)
    if has_conditional:
        cond_batch = _pad_sequences(conditionals, pad_idx)
        return (reactant_batch, product_batch, cond_batch,
                value_batch, full_length_batch, tgt_length_batch)
    else:
        return (reactant_batch, product_batch,
                value_batch, full_length_batch, tgt_length_batch)

def classifier_evaluation(config, epoch, model, val_loader, run, device, target_mean, target_std):
    '''
        evaluate classifier
    '''
    model.eval()
    ces = []
    accuracies = []
    metrics = {'CCE': [], 'Accuracy': []}
    
    # Add memory debugging
    print(f"Memory before evaluation: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    torch.cuda.empty_cache()  # Clear cache before evaluation
    
    #with torch.no_grad():
    with torch.cuda.amp.autocast(enabled=False):
        for i, batch in enumerate(val_loader):
            try:
                if config.classifier_guidance.predictor_type=='neural_network':
                    partial_seqs, prop_batch, full_length_batch, src_length_batch = batch
                    product_batch = torch.zeros_like(src_batch) # not used
                elif config.classifier_guidance.predictor_type=='encoderdecoder_classifier':
                    partial_seqs, product_batch, prop_batch, full_length_batch, src_length_batch = batch
                else:
                    raise ValueError(f'Invalid predictor type: {config.classifier_guidance.predictor_type}')
                #print(f'evaluating src_batch with size: {src_batch.shape}')
                prop_batch = prop_batch.to(device)
                if config.classifier_guidance.predictor_type=='neural_network':
                    partial_seqs = partial_seqs.to(device)
                    pred = model(partial_seqs)
                elif config.classifier_guidance.predictor_type=='encoderdecoder_classifier':
                    partial_seqs = partial_seqs.to(device)
                    product_batch = product_batch.to(device)
                    pred = model(partial_seqs, product_batch)
                else:
                    raise ValueError(f'Invalid predictor type: {config.classifier_guidance.predictor_type}')
                prop_pred = torch.argmax(pred, dim=1)
                loss = compute_loss(config, pred, src_length_batch, full_length_batch, prop_batch, device)
                accuracy = (prop_pred == prop_batch.squeeze()).float().mean()
                ces.append(loss.item())
                accuracies.append(accuracy.item())
                # Clean up after each batch
                del src_batch, prop_batch, pred, prop_pred, loss, accuracy
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"Error on batch {i}: {e}")
                print(f"Memory at error: {torch.cuda.memory_allocated()/1e9:.2f} GB")
                break
    if ces:
        metrics['CCE'] = sum(ces) / len(ces)
        metrics['Accuracy'] = sum(accuracies) / len(accuracies)
        run.log({'validation/CCE': metrics['CCE']})
        run.log({'validation/Accuracy': metrics['Accuracy']})
    return metrics   

def evaluate_property_predictor(
    model, 
    val_loader, 
    target_mean, 
    target_std, 
    config, 
    run, 
    epoch, 
    scheduler, 
    device, 
    onmt_generator_wrapper=None, 
    old_predictor_model=None,
    ce_class_weights=None
):
    '''
        evaluate property predictor
    '''
    start_time = time.time()
    if config.classifier_guidance.train.stratified_evaluation:
        print(f'======= using stratified evaluation =======')
        #metrics = stratified_evaluation(config, epoch, model, val_loader, run, device, target_mean, target_std)
        if config.classifier_guidance.predictor_type=='encoderdecoder_classifier':
            metrics = stratified_evaluation_encoderdecoder_classifier(config, epoch, model, val_loader, run, device, target_mean, target_std)
        elif config.classifier_guidance.property=='reaction_type' or config.classifier_guidance.property=='tanimoto':
            metrics = stratified_evaluation_encoder_only(
                config, epoch, model, val_loader, 
                run, device, target_mean, target_std,
                onmt_generator_wrapper=onmt_generator_wrapper,
                ce_class_weights=ce_class_weights
            )
        else:
            raise ValueError(f'Invalid predictor type: {config.classifier_guidance.predictor_type}')
        if run is not None:
            for bin_range, metrics in metrics.items():
                if config.classifier_guidance.property=='tanimoto':
                    run.log({f'validation-{bin_range[0]}-{bin_range[1]}%/{n}':v for n,v in metrics.items()})
                else:
                    run.log({f'validation-{bin_range[0]}-{bin_range[1]}%/type_{c}/{n}':v for c,d in metrics.items() for n,v in d.items()})
            print(f'===== evaluation time: {time.time() - start_time} for epoch {epoch} =====')
    elif config.classifier_guidance.train.classifier_evaluation:
        metrics = classifier_evaluation(config, epoch, model, val_loader, run, device, target_mean, target_std)
        if run is not None:
            for k, v in metrics.items():
                run.log({f'validation-{k}':v})
            print(f'===== evaluation time: {time.time() - start_time} for epoch {epoch} =====')
    else:
        raise ValueError('Only supports stratified evaluation for now')
        #metrics = regular_evaluation(model, val_loader, target_mean, target_std, device)
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) and 'accuracy' in metrics:
        scheduler.step(metrics['accuracy'])
    return metrics

def save_checkpoint(config, run, model, optimizer, scheduler, epoch, target_mean, target_std, metrics):
    '''
        save checkpoint
    '''
    dir_path = os.path.join(PROJECT_ROOT, 'experiments', config.general.experiment_name, 'checkpoints')
    os.makedirs(dir_path, exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'target_mean': target_mean,
        'target_std': target_std,
        'metrics': metrics,
    }, os.path.join(PROJECT_ROOT, 'experiments', config.general.experiment_name, 'checkpoints', f'checkpoint_{epoch}.pt'))
    print(f'======= saved checkpoint to {os.path.join(PROJECT_ROOT, "experiments", config.general.experiment_name, "checkpoints", f"checkpoint_{epoch}.pt")}')
    if config.general.wandb.mode == 'online':
        artifact = wandb.Artifact(name=f'model_{run.id}', type=f'predictor_{config.classifier_guidance.property}')
        artifact.add_file(os.path.join(PROJECT_ROOT, 'experiments', config.general.experiment_name, 'checkpoints', f'checkpoint_{epoch}.pt'))
        run.log_artifact(artifact, aliases=[f'epoch{epoch}'])

def _compute_ranking_loss(config, generator_logits, classifier_logits, compute_average_loss=True):
    '''
        compute ranking loss
    '''
    if config.classifier_guidance.train.ranking_loss_type=='margin':
        return margin_ranking_loss(generator_logits, classifier_logits)
    # elif config.classifier_guidance.train.ranking_loss_type=='margin_plus_ce':
    #     return margin_plus_ce_ranking_loss(generator_logits, classifier_logits, target_tokens)
    else:
        raise ValueError(f'Invalid ranking loss type: {config.classifier_guidance.train.ranking_loss_type}')    

def margin_ranking_loss(
    config,
    correct_combined_logits,
    other_combined_logits,
    classifier_logits,  # New: for logit regularization
):
    """
    Margin loss that ensures the correct token beats the generator's top-k
    predictions in the guided logits.
    
    Args:
        correct_combined_logits: Combined logits for correct token
        other_combined_logits: Combined logits for generator's top predictions
        margin: Minimum margin between correct and negative tokens
        margin_max: Maximum margin (caps how far apart logits can be pushed)
        classifier_logits: Raw classifier logits (for regularization)
        logit_reg_weight: Weight for L2 regularization on classifier logits
    
    Returns:
        Loss tensor (same shape as input for downstream reduction)
    """
    margin = config.classifier_guidance.train.ranking_loss_margin
    margin_max = config.classifier_guidance.train.ranking_loss_margin_max
    logit_reg_weight = config.classifier_guidance.train.ranking_loss_logit_reg_weight
    gaps = correct_combined_logits - other_combined_logits
    
    # Penalize if gap too small
    margin_violations = F.relu(margin - gaps)
    
    # Optionally penalize if gap too large
    if margin_max is not None:
        margin_excess = F.relu(gaps - margin_max)
        margin_violations = margin_violations + margin_excess
    
    # Optionally add L2 regularization on classifier logit magnitudes
    if classifier_logits is not None and logit_reg_weight > 0:
        logit_reg = logit_reg_weight * (classifier_logits ** 2).mean()
        # Return tuple or add to violations depending on your reduction strategy
        return margin_violations, logit_reg

    # Per-sample stats (then bin them like your other metrics)
    gap_mean = gaps.mean(dim=-1)  # (batch_size,)
    gap_min = gaps.min(dim=-1).values
    gap_max = gaps.max(dim=-1).values

    clf_logit_range = classifier_logits.max(dim=-1).values - classifier_logits.min(dim=-1).values
    clf_logit_std = classifier_logits.std(dim=-1)

    if classifier_logits.shape[-1] == 1:  # regression
        clf_logit_range = classifier_logits.max() - classifier_logits.min()
        clf_logit_std = classifier_logits.std()
    else:
        clf_logit_range = classifier_logits.max(dim=-1).values - classifier_logits.min(dim=-1).values
        clf_logit_std = classifier_logits.std(dim=-1)

    metrics = {
        'gap_mean': gap_mean,
        'gap_min': gap_min,
        'gap_max': gap_max,
        'clf_logit_range': clf_logit_range,
        'clf_logit_std': clf_logit_std,
    }
    
    return margin_violations, metrics

def margin_ranking_loss_old(
    correct_combined_logits,
    other_combined_logits,
    margin: float = 1.0
):
    """
    Margin loss that ensures the correct token beats the generator's top-k
    predictions in the guided logits.
    
    Args:
        generator_logits: Generator logits (batch, seq_len, vocab_size)
        classifier_logits: Classifier logits (batch, seq_len, vocab_size), already aligned
        margin: Minimum margin between correct and negative tokens
    
    Returns:
        Scalar loss value
    """
    gaps = correct_combined_logits - other_combined_logits
    # print('-'*100)
    # print(f'correct_combined_logits.shape: {correct_combined_logits.shape}')
    # print(f'other_combined_logits.shape: {other_combined_logits.shape}')
    # print(f'correct_combined_logits[0,...]: {correct_combined_logits[0,...]}')
    # print(f'other_combined_logits[0,...]: {other_combined_logits[0,...]}')
    # print(f'correct_combined_logits: {correct_combined_logits.mean()}, std: {correct_combined_logits.std()}')
    # print(f'other_combined_logits: {other_combined_logits.mean()}, std: {other_combined_logits.std()}')
    # print(f"Mean gap: {gaps.mean()}, Std: {gaps.std()}")
    # print(f"Min gap: {gaps.min()}, 25th percentile: {gaps.quantile(0.25)}")
    margin_violations = F.relu(margin - (gaps))
    violation_rate = (margin_violations > 0).float().mean()
    # print(f'Violation rate: {violation_rate}')
    # print('-'*100)
    return margin_violations

def margin_plus_ce_ranking_loss(
    generator_logits: torch.Tensor,
    classifier_logits: torch.Tensor,
    target_tokens: torch.Tensor,
    margin: float = 1.0,
    top_k_negatives: int = 10,
    ce_weight: float = 1.0,
    padding_idx: int = 1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Combined loss:
    1. CE on guided logits (smooth optimization, probability calibration)
    2. Margin loss against generator's top-k (explicit ranking correction)
    
    Args:
        generator_logits: Generator logits (batch, seq_len, vocab_size)
        classifier_logits: Classifier logits (batch, seq_len, vocab_size), already aligned
        target_tokens: Correct next tokens (batch, seq_len)
        margin: Minimum margin between correct and negative tokens
        top_k_negatives: Number of generator's top predictions to use as negatives
        ce_weight: Weight for the CE loss term
        padding_idx: Token ID to ignore in loss computation
    
    Returns:
        Tuple of (total_loss, dict with individual loss components for logging)
    """
    guided = generator_logits + classifier_logits
    batch_size, seq_len, vocab_size = guided.shape
    # === CE Loss on guided logits ===
    ce_loss = F.cross_entropy(
        guided.view(-1, vocab_size),
        target_tokens.view(-1),
        ignore_index=padding_idx,
        reduction='mean'
    )
    correct_guided = guided[..., 0].flatten(0,1).unsqueeze(-1)
    topk_guided = guided[..., 1:].flatten(0,1)
    # Margin violations
    margin_violations = F.relu(margin - (correct_guided - topk_guided))
    margin_loss = margin_violations.mean()
    # === Combine ===
    total_loss = margin_loss + ce_weight * ce_loss
    return total_loss, {
        'margin_loss': margin_loss.detach(),
        'ce_loss': ce_loss.detach(),
        'total_loss': total_loss.detach(),
    }

def compute_ce_loss(
    config,
    correct_token_pred,
    correct_targets,
    ce_class_weights=None
):
    ce_loss = F.cross_entropy(
        correct_token_pred,
        correct_targets.long(),
        weight=ce_class_weights,
        reduction='none',
        #label_smoothing=config.classifier_guidance.train.label_smoothing
    )
    return ce_loss

def compute_ranking_loss(
    config,
    pred,
    value_batch_normalized,
    first_token_mask,
    token_onmt_logits,
    compute_average_loss=True
):
    k = config.classifier_guidance.train.top_k_negatives
    batch_size = value_batch_normalized.shape[0]//k
    class_pred = pred[torch.arange(pred.shape[0]), value_batch_normalized.squeeze()].reshape(batch_size, -1)
    token_onmt_logits = token_onmt_logits.reshape(batch_size, -1)
    ranking_loss = _compute_ranking_loss(
        config=config,
        generator_logits=token_onmt_logits,
        classifier_logits=class_pred,
        compute_average_loss=compute_average_loss
    )
    return ranking_loss

def compute_loss_encoder_only(
    config, 
    pred, 
    tgt_length_batch, 
    full_length_batch, 
    value_batch_normalized,
    device, 
    token_onmt_logits=None,
    top_k_with_correct=None,
    first_token_mask=None
):
    '''
        compute loss
    '''
    assert token_onmt_logits is not None or not config.classifier_guidance.train.with_ranking_loss, 'ONMT logits are required for ranking loss'
    if config.classifier_guidance.as_regression and config.classifier_guidance.train.loss=='ce':
        raise ValueError('CE loss is not supported for regression')
    if config.classifier_guidance.train.loss=='mse':
        loss = F.mse_loss(pred, value_batch_normalized, reduction='none')
    elif config.classifier_guidance.train.loss=='nll':
        # TODO: add weighted loss here too
        assert isinstance(pred, tuple) and len(pred) == 2, 'NLL loss requires a tuple of (mean, log_var)'
        loss = nll_loss(pred[0], pred[1], value_batch_normalized)
    elif config.classifier_guidance.train.loss=='ce':
        if value_batch_normalized.shape[-1] == 1:
            value_batch_normalized = value_batch_normalized.long().squeeze(1)
        else:
            value_batch_normalized = value_batch_normalized.long()
        # batch_size, seq_len, num_classes = pred.shape
        # pred_flat = pred.view(-1, pred.shape[-1])
        # labels_flat = value_batch_normalized.view(-1).long()
        if config.classifier_guidance.train.with_ranking_loss:
            # compute cross entropy for the true partial sequences
            k = config.classifier_guidance.train.top_k_negatives
            ce_pred = pred.reshape(-1, k, pred.shape[-1])[first_token_mask]
            correct_value_batch_normalized = value_batch_normalized.reshape(-1, k)[first_token_mask]
            ce_loss = F.cross_entropy(
                ce_pred, 
                correct_value_batch_normalized, 
                reduction='none', 
                label_smoothing=config.classifier_guidance.train.label_smoothing
            )
            # compare the true partial sequences to the other completions in the ranking loss
            # rep_value_batch_normalized = value_batch_normalized.repeat_interleave(k, dim=-1).unsqueeze(1)
            # class_logits = pred[torch.arange(pred.shape[0]), rep_value_batch_normalized.squeeze()].reshape(-1, k)
            # token_onmt_logits = token_onmt_logits.reshape(-1, k)
            # # compute ranking loss with the topk tokens
            wrong_value_batch_normalized = value_batch_normalized.reshape(-1, k)[~first_token_mask]
            wrong_pred = pred.reshape(-1, k, pred.shape[-1])[~first_token_mask]
            wrong_token_onmt_logits = token_onmt_logits.reshape(-1, k)[~first_token_mask]
            class_wrong_pred = wrong_pred[torch.arange(wrong_pred.shape[0]), wrong_value_batch_normalized.squeeze()]
            ranking_loss = _compute_ranking_loss(
                config=config,
                generator_logits=wrong_token_onmt_logits,
                classifier_logits=class_wrong_pred
            )
            loss = ce_loss + ranking_loss
        else:
            loss = F.cross_entropy(pred, value_batch_normalized, reduction='none', label_smoothing=config.classifier_guidance.train.label_smoothing)
    else:
        raise ValueError(f'Invalid loss function: {config.classifier_guidance.train.loss}')
    if config.classifier_guidance.train.weighted_loss:
        weights = (tgt_length_batch.unsqueeze(1)/full_length_batch).to(device)
        loss = loss * weights
        loss = loss.sum()/weights.sum()
    else:
        loss = loss.mean()
    return loss

def compute_loss(
    config, 
    pred, 
    tgt_length_batch, 
    full_length_batch, 
    value_batch_normalized,
    device, 
    token_onmt_logits=None,
    top_k_with_correct=None,
    first_token_mask=None
):
    '''
        compute loss
    '''
    assert token_onmt_logits is not None or not config.classifier_guidance.train.with_ranking_loss, 'ONMT logits are required for ranking loss'
    if config.classifier_guidance.as_regression and config.classifier_guidance.train.loss=='ce':
        raise ValueError('CE loss is not supported for regression')
    if config.classifier_guidance.train.loss=='mse':
        loss = F.mse_loss(pred, value_batch_normalized, reduction='none')
    elif config.classifier_guidance.train.loss=='nll':
        # TODO: add weighted loss here too
        assert isinstance(pred, tuple) and len(pred) == 2, 'NLL loss requires a tuple of (mean, log_var)'
        loss = nll_loss(pred[0], pred[1], value_batch_normalized)
    elif config.classifier_guidance.train.loss=='ce':
        if value_batch_normalized.shape[-1] == 1:
            value_batch_normalized = value_batch_normalized.long().squeeze(1)
        else:
            value_batch_normalized = value_batch_normalized.long()
        # batch_size, seq_len, num_classes = pred.shape
        # pred_flat = pred.view(-1, pred.shape[-1])
        # labels_flat = value_batch_normalized.view(-1).long()
        if config.classifier_guidance.train.with_ranking_loss:
            # compute cross entropy for the true partial sequences
            ce_pred = pred[first_token_mask[:,0]]
            loss = F.cross_entropy(
                ce_pred, 
                value_batch_normalized, 
                reduction='none', 
                label_smoothing=config.classifier_guidance.train.label_smoothing
            )
            # compare the true partial sequences to the other completions in the ranking loss
            k = config.classifier_guidance.train.top_k_negatives
            rep_value_batch_normalized = value_batch_normalized.repeat_interleave(k, dim=-1).unsqueeze(1)
            class_logits = pred[torch.arange(pred.shape[0]), rep_value_batch_normalized.squeeze()].reshape(-1, k)
            token_onmt_logits = token_onmt_logits.reshape(-1, k)
            # compute ranking loss with the topk tokens
            loss = loss + _compute_ranking_loss(
                config=config,
                generator_logits=token_onmt_logits,
                classifier_logits=class_logits,
                target_tokens=top_k_with_correct
            )
        else:
            loss = F.cross_entropy(pred, value_batch_normalized, reduction='none', label_smoothing=config.classifier_guidance.train.label_smoothing)
    else:
        raise ValueError(f'Invalid loss function: {config.classifier_guidance.train.loss}')
    if config.classifier_guidance.train.weighted_loss:
        weights = (tgt_length_batch.unsqueeze(1)/full_length_batch).to(device)
        loss = loss * weights
        loss = loss.sum()/weights.sum()
    else:
        loss = loss.mean()
    return loss

def compute_class_weights(train_df, num_classes, wrong_token_class=11, device='cuda'):
    """
    Compute inverse-frequency weights for CE loss.
    
    Call this once before training and pass the weights to compute_ce_loss.
    """
    labels = train_df["property"].values
    # Only count real classes (exclude wrong-token)
    real_labels = labels[labels != wrong_token_class]
    counts = np.bincount(real_labels.astype(int), minlength=num_classes)
    
    # Inverse frequency, clamped to avoid division by zero
    # +1 smoothing so rare classes don't get infinite weight
    weights = len(real_labels) / (num_classes * (counts + 1))
    
    # Include wrong-token class weight (class 11) — keep it at 1.0
    # so it doesn't dominate or get suppressed
    full_weights = np.ones(num_classes)  # +1 for wrong token class
    full_weights[:num_classes] = weights
    
    return torch.tensor(full_weights, dtype=torch.float32, device=device)

def move_batch_to_device(reactant_batch, product_batch, value_batch,
                         full_length_batch, tgt_length_batch, device):
    """Move all batch tensors to device with non_blocking transfers."""
    return (
        reactant_batch.to(device, non_blocking=True).long(),
        product_batch.to(device, non_blocking=True).long(),
        value_batch.to(device, non_blocking=True).float(),
        full_length_batch.to(device, non_blocking=True).long(),
        tgt_length_batch.to(device, non_blocking=True).long(),
    )

def normalize_targets(value_batch, target_mean, target_std, as_regression):
    """Normalize regression targets or cast to long for classification."""
    if as_regression:
        return ((value_batch - target_mean) / target_std).squeeze(-1)
    else:
        return value_batch.long().squeeze(-1)

def merge_sequences_without_interior_padding(base_batch, sequences_to_append, pad_idx=1):
    """
    Concatenate base + appended sequences with all padding stripped and
    pushed to the end. No interior blanks.
    """
    batch_size = base_batch.shape[0]
    device = base_batch.device
    # Compute real lengths for all inputs
    base_is_pad = (base_batch == pad_idx)
    base_lengths = (~base_is_pad).sum(dim=1)
    seq_real_lengths = []
    for seq in sequences_to_append:
        seq_real_lengths.append((seq != pad_idx).sum(dim=1))
    # Output width = max total real tokens across batch
    total_real = base_lengths.clone()
    for rl in seq_real_lengths:
        total_real = total_real + rl
    total_len = total_real.max().item()
    # Left-align base
    shift_indices = torch.argsort(base_is_pad.int(), dim=1)
    shifted_base = torch.gather(base_batch, 1, shift_indices)
    result = torch.full(
        (batch_size, total_len), pad_idx,
        dtype=base_batch.dtype, device=device,
    )
    copy_len = min(base_batch.shape[1], total_len)
    result[:, :copy_len] = shifted_base[:, :copy_len]
    # Insert each appended sequence's real tokens contiguously
    insert_offset = base_lengths
    range_grid = torch.arange(total_len, device=device).unsqueeze(0)
    for seq, real_len in zip(sequences_to_append, seq_real_lengths):
        max_seq_len = seq.shape[1]
        # Left-align this sequence
        seq_is_pad = (seq == pad_idx)
        seq_shift = torch.argsort(seq_is_pad.int(), dim=1)
        seq_shifted = torch.gather(seq, 1, seq_shift)
        # Mask: position j gets token if insert_offset <= j < insert_offset + real_len
        mask = ((range_grid >= insert_offset.unsqueeze(1))
                & (range_grid < (insert_offset + real_len).unsqueeze(1)))
        # Build the flat values to insert: for each row, take the first real_len tokens
        # We need to map mask positions back to seq_shifted columns
        # Column index within the appended seq = position - insert_offset
        col_indices = range_grid - insert_offset.unsqueeze(1)  # (batch, total_len)
        col_indices = col_indices.clamp(0, max_seq_len - 1)    # safe indexing
        # Gather from shifted seq
        values = torch.gather(seq_shifted, 1, col_indices)
        # Write only where mask is True
        result[mask] = values[mask]
        insert_offset = insert_offset + real_len
    return result
    
def augment_and_combine_sequences(
    config, wrong_topk_last_tokens, correct_tokens,
    tgt_length, reactant_batch, product_batch,
    conditional_batch=None,
):
    k = config.classifier_guidance.train.top_k_negatives
    device = reactant_batch.device

    all_last_tokens = torch.cat(
        [correct_tokens.unsqueeze(1), wrong_topk_last_tokens], dim=-1
    )
    aug_reactant_batch = reactant_batch.repeat_interleave(k + 1, 0)
    new_batch_size = aug_reactant_batch.shape[0]
    aug_tgt_idx = tgt_length.repeat_interleave(k + 1) - 1
    aug_reactant_batch[torch.arange(new_batch_size, device=device), aug_tgt_idx] = \
        all_last_tokens.flatten()

    if not config.classifier_guidance.with_product:
        return aug_reactant_batch

    # Build the sequences to append: [sep, product] and optionally [sep, conditional]
    separator_idx = get_separator(config)[0]

    aug_product_batch = product_batch.repeat_interleave(k + 1, dim=0)
    sep_batch = torch.full(
        (new_batch_size, 1), separator_idx,
        dtype=torch.long, device=device
    )
    sep_product = torch.cat([sep_batch, aug_product_batch], dim=1)

    to_append = [sep_product]

    if conditional_batch is not None:
        aug_cond_batch = conditional_batch.repeat_interleave(k + 1, dim=0)
        sep_cond = torch.cat([sep_batch, aug_cond_batch], dim=1)
        to_append.append(sep_cond)

    return merge_sequences_without_interior_padding(
        aug_reactant_batch, to_append,
        pad_idx=1,
    )

def assemble_model_input(reactant_batch, product_batch, config,
                         conditional_batch=None, separator_idx=None):
    """
    Concatenate input tensors for the property predictor.

    For reaction_type: [partial_reactant] + sep + [product]
    For tanimoto:      [partial_reactant] + sep + [product] + sep + [conditional_precursor]

    This replaces any inline concatenation logic scattered across
    run_model_encoder_only and augment_and_combine_sequences.

    Args:
        reactant_batch: (batch_size, seq_len) — partial reactant tokens
        product_batch: (batch_size, prod_len) — product tokens
        config: hydra config
        conditional_batch: (batch_size, cond_len) — conditional precursor tokens (tanimoto only)
        separator_idx: int — vocabulary index of the separator token

    Returns:
        (batch_size, total_len) tensor ready for model.forward()
    """
    if separator_idx is None:
        separator_idx = get_separator(config)[0]

    batch_size = reactant_batch.size(0)
    sep = torch.full((batch_size, 1), separator_idx,
                     dtype=torch.long, device=reactant_batch.device)

    parts = [reactant_batch, sep, product_batch]

    if conditional_batch is not None and conditional_batch.size(1) > 0:
        parts.extend([sep, conditional_batch])

    return torch.cat(parts, dim=1).long()



def move_batch_to_device(reactant_batch, product_batch, value_batch,
                         full_length_batch, tgt_length_batch, device):
    return (
        reactant_batch.to(device, non_blocking=True),
        product_batch.to(device, non_blocking=True),
        value_batch.to(device, non_blocking=True).float(),
        full_length_batch.to(device, non_blocking=True),
        tgt_length_batch.to(device, non_blocking=True),
    )


def normalize_targets(value_batch, target_mean, target_std, as_regression):
    if as_regression:
        return ((value_batch - target_mean) / target_std).squeeze(-1)
    else:
        return value_batch.long().squeeze(-1)



def mask_blank_tokens(config, reactant_batch, product_batch):
    """Backwards-compatible wrapper."""
    return merge_sequences_without_interior_padding(
        reactant_batch, [product_batch], pad_idx=1
    )


# ---------------------------------------------------------------------------
# Input assembly helpers
# ---------------------------------------------------------------------------

def _prepend_separator(batch, separator_idx):
    """Prepend a separator token column to a batch: sep_batch = [sep | batch]."""
    batch_size = batch.size(0)
    sep = torch.full(
        (batch_size, 1), separator_idx,
        dtype=torch.long, device=batch.device,
    )
    return torch.cat([sep, batch], dim=1)


def build_model_input_no_ranking(config, reactant_batch, product_batch,
                                 conditional_batch=None):
    """
    Assemble model input for the non-ranking path.
    Handles reactant + product + optional conditional with no interior blanks.

    Returns:
        model_input: (batch_size, total_len) tensor
    """
    if not config.classifier_guidance.with_product:
        # No product concatenation — just reactant (possibly with conditional)
        if conditional_batch is not None:
            separator_idx = get_separator(config)[0]
            sep_cond = _prepend_separator(conditional_batch, separator_idx)
            return merge_sequences_without_interior_padding(
                reactant_batch, [sep_cond], pad_idx=1,
            )
        return reactant_batch

    separator_idx = get_separator(config)[0]
    sep_product = _prepend_separator(product_batch, separator_idx)

    to_append = [sep_product]

    if conditional_batch is not None:
        sep_cond = _prepend_separator(conditional_batch, separator_idx)
        to_append.append(sep_cond)

    return merge_sequences_without_interior_padding(
        reactant_batch, to_append, pad_idx=1,
    )


# ---------------------------------------------------------------------------
# Ranking data construction (updated to accept conditional)
# ---------------------------------------------------------------------------

def build_ranking_data(config, onmt_generator_wrapper, product_batch,
                       reactant_batch, tgt_length_batch, device):
    """
    Under no_grad: find top-k wrong tokens and collect generator logits.

    Returns dict with:
        - all_last_logits: generator logits for correct + wrong tokens
        - correct_tokens, wrong_topk_indices
        - k: number of negative tokens
        - aug_reactant_batch: augmented reactant sequences (NOT yet merged with product)
        - aug_tgt_idx: target indices in augmented batch
    """
    k = config.classifier_guidance.train.top_k_negatives
    batch_size = reactant_batch.size(0)

    with torch.no_grad():
        product_src_lengths = (product_batch != 1).sum(dim=1)
        correct_tokens = reactant_batch[
            torch.arange(batch_size, device=device),
            tgt_length_batch - 1
        ].long()

        onmt_logits = onmt_generator_wrapper.get_all_position_logits(
            src_tensor=product_batch,
            tgt_tensor=reactant_batch,
            src_lengths=product_src_lengths,
        )
        vocab_size = onmt_logits.shape[-1]

        last_indices = (tgt_length_batch - 2).clamp(min=0).long()
        batch_indices = torch.arange(batch_size, device=device)
        last_logits = onmt_logits[batch_indices, last_indices, :]

        correct_token_mask = get_mask_token(batch_size, correct_tokens, vocab_size)
        order_logits = last_logits.clone()
        order_logits[correct_token_mask.bool()] = -float('inf')
        _, wrong_topk_indices = order_logits.topk(k, dim=-1)

        assert (wrong_topk_indices != correct_tokens.unsqueeze(1)).all(), \
            'Correct tokens found in top-k wrong tokens'

        all_last_tokens = torch.cat(
            [correct_tokens.unsqueeze(1), wrong_topk_indices], dim=-1
        )
        all_last_logits = torch.gather(last_logits, dim=-1, index=all_last_tokens)

    return {
        'all_last_logits': all_last_logits,
        'correct_tokens': correct_tokens,
        'wrong_topk_indices': wrong_topk_indices,
        'batch_size': batch_size,
        'k': k,
    }

def compute_main_loss(config, predictions, targets, ce_class_weights=None):
    loss_type = config.classifier_guidance.train.loss
    if loss_type == 'ce':
        return compute_ce_loss(config, predictions, targets, ce_class_weights)
    elif loss_type == 'mse':
        return F.mse_loss(predictions.squeeze(-1), targets, reduction='none')
    else:
        raise ValueError(f'Invalid loss type: {loss_type}')


def build_augmented_model_input(config, ranking_data, reactant_batch, product_batch,
                                tgt_length_batch, conditional_batch=None):
    """
    Build augmented sequences for the ranking path, with proper blank handling.

    This replaces the old augment_and_combine_sequences.
    All sequences (reactant, product, conditional) are merged in one pass
    via merge_sequences_without_interior_padding.

    Returns:
        model_input: (batch_size * (k+1), total_len) tensor
    """
    k = ranking_data['k']
    correct_tokens = ranking_data['correct_tokens']
    wrong_topk_indices = ranking_data['wrong_topk_indices']
    device = reactant_batch.device
    # Build augmented reactant batch: correct token + k wrong tokens
    all_last_tokens = torch.cat(
        [correct_tokens.unsqueeze(1), wrong_topk_indices], dim=-1
    )
    aug_reactant = reactant_batch.repeat_interleave(k + 1, dim=0)
    new_batch_size = aug_reactant.shape[0]
    aug_tgt_idx = tgt_length_batch.repeat_interleave(k + 1) - 1
    aug_reactant[torch.arange(new_batch_size, device=device), aug_tgt_idx] = \
        all_last_tokens.flatten()
    if not config.classifier_guidance.with_product:
        return aug_reactant
    # Build all sequences to append, then merge in one pass
    separator_idx = get_separator(config)[0]
    aug_product = product_batch.repeat_interleave(k + 1, dim=0)
    sep_product = _prepend_separator(aug_product, separator_idx)
    to_append = [sep_product]
    if conditional_batch is not None:
        aug_cond = conditional_batch.repeat_interleave(k + 1, dim=0)
        sep_cond = _prepend_separator(aug_cond, separator_idx)
        to_append.append(sep_cond)
    return merge_sequences_without_interior_padding(
        aug_reactant, to_append, pad_idx=1,
    )

def compute_ranking_loss_from_logits(config, reshaped_pred, targets,
                                     all_last_logits, batch_size, k):
    prop = config.classifier_guidance.property

    if prop == 'reaction_type':
        expanded_targets = targets.view(batch_size, 1, 1).expand(-1, k + 1, 1)
        class_logits = torch.gather(reshaped_pred, dim=-1, index=expanded_targets).squeeze(-1)
    elif prop == 'tanimoto':
        class_logits = reshaped_pred.view(batch_size, k + 1) * \
                       config.classifier_guidance.train.tanimoto_logits_weight
    else:
        raise ValueError(f'Unknown property: {prop}')

    combined_logits = all_last_logits + class_logits
    combined_logits = combined_logits - torch.logsumexp(combined_logits, dim=-1, keepdim=True)
    combined_logits = torch.nan_to_num(combined_logits, neginf=-1e9)
    correct_combined = combined_logits[:, :1]
    other_combined = combined_logits[:, 1:]
    correct_token_pred = reshaped_pred[:, 0, :]
    ranking_loss, ranking_metrics = margin_ranking_loss(
        config, correct_combined, other_combined,
        classifier_logits=correct_token_pred,
    )
    return ranking_loss, ranking_metrics, correct_token_pred


def run_model_forward_and_loss(
    config, model, onmt_generator_wrapper,
    target_mean, target_std,
    reactant_batch, product_batch, value_batch,
    full_length_batch, tgt_length_batch,
    device,
    conditional_batch=None,
    compute_ranking=True,
    return_details=False,
    ce_class_weights=None,
):
    """
    Full forward pass + loss computation for the property predictor.

    Handles both reaction_type and tanimoto. When conditional_batch is
    provided, it is concatenated with reactant and product using
    merge_sequences_without_interior_padding (no interior blanks).
    """
    # --- Move data to device ---
    reactant_batch, product_batch, value_batch, full_length_batch, tgt_length_batch = \
        move_batch_to_device(
            reactant_batch, product_batch, value_batch,
            full_length_batch, tgt_length_batch, device,
        )
    if conditional_batch is not None:
        conditional_batch = conditional_batch.to(device, non_blocking=True)
    batch_size = reactant_batch.size(0)
    targets = normalize_targets(
        value_batch, target_mean, target_std,
        config.classifier_guidance.as_regression,
    )
    # --- Forward pass ---
    if compute_ranking:
        assert onmt_generator_wrapper is not None, \
            'ONMT generator wrapper required for ranking loss'
        ranking_data = build_ranking_data(
            config, onmt_generator_wrapper, product_batch,
            reactant_batch, tgt_length_batch, device,
        )
        k = ranking_data['k']
        # Build augmented input with all sequences merged blank-free
        model_input = build_augmented_model_input(
            config, ranking_data,
            reactant_batch, product_batch, tgt_length_batch,
            conditional_batch=conditional_batch,
        )
        pred = model(model_input)
        num_classes = pred.shape[-1]
        reshaped_pred = pred.view(batch_size, k + 1, num_classes)
        ranking_loss, ranking_metrics, correct_token_pred = \
            compute_ranking_loss_from_logits(
                config, reshaped_pred, targets,
                ranking_data['all_last_logits'], batch_size, k,
            )
    else:
        # Non-ranking: assemble input in one pass
        model_input = build_model_input_no_ranking(
            config, reactant_batch, product_batch,
            conditional_batch=conditional_batch,
        )

        pred = model(model_input)
        correct_token_pred = pred
        ranking_loss = torch.zeros(batch_size, device=device)
        ranking_metrics = {}

    # --- Loss ---
    main_loss = compute_main_loss(config, correct_token_pred, targets, ce_class_weights)

    if compute_ranking:
        loss = (config.classifier_guidance.train.ce_weight * main_loss
                + config.classifier_guidance.train.ranking_weight
                * ranking_loss.mean(dim=-1))
    else:
        loss = main_loss

    # Reduce to scalar
    if config.classifier_guidance.train.weighted_loss:
        weights = tgt_length_batch / full_length_batch.squeeze(-1)
        loss = (loss * weights).sum() / weights.sum()
    else:
        loss = loss.mean()

    if not return_details:
        return loss

    return {
        'loss': loss,
        'main_loss': main_loss,
        'ranking_loss': ranking_loss,
        'predictions': correct_token_pred,
        'targets': targets,
        'ranking_metrics': ranking_metrics,
    }

def unpack_batch(batch):
    """
    Unpack a batch from the dataloader.

    Returns a dict so the rest of the code doesn't depend on tuple position.
    Handles both 5-element (reaction_type) and 6-element (tanimoto) batches.
    """
    if len(batch) == 6:
        reactant, product, conditional, value, full_length, tgt_length = batch
        return {
            'reactant_batch': reactant,
            'product_batch': product,
            'conditional_batch': conditional,
            'value_batch': value,
            'full_length_batch': full_length,
            'tgt_length_batch': tgt_length,
        }
    else:
        reactant, product, value, full_length, tgt_length = batch
        return {
            'reactant_batch': reactant,
            'product_batch': product,
            'conditional_batch': None,
            'value_batch': value,
            'full_length_batch': full_length,
            'tgt_length_batch': tgt_length,
        }

def train_epoch(
    model, train_loader, optimizer, config, device, epoch,
    target_mean=None, target_std=None,
    scheduler=None, run=None,
    onmt_generator_wrapper=None, ce_class_weights=None,
):
    """
    One training epoch. Now handles both reaction_type and tanimoto batches
    via unpack_batch.
    """
    model.train()
    epoch_start = time.time()
    if target_mean is not None:
        target_mean = target_mean.to(device)
    if target_std is not None:
        target_std = target_std.to(device)
    compute_ranking = config.classifier_guidance.train.with_ranking_loss
    total_loss = 0.0
    total_main_loss = 0.0
    total_ranking_loss = 0.0
    n_batches = len(train_loader)
    for batch in train_loader:
        b = unpack_batch(batch)
        optimizer.zero_grad()
        details = run_model_forward_and_loss(
            config=config,
            model=model,
            onmt_generator_wrapper=onmt_generator_wrapper,
            target_mean=target_mean,
            target_std=target_std,
            reactant_batch=b['reactant_batch'],
            product_batch=b['product_batch'],
            conditional_batch=b['conditional_batch'],  # None for reaction_type
            value_batch=b['value_batch'],
            full_length_batch=b['full_length_batch'],
            tgt_length_batch=b['tgt_length_batch'],
            device=device,
            compute_ranking=compute_ranking,
            return_details=True,
            ce_class_weights=ce_class_weights,
        )
        details['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += details['loss'].item()
        total_main_loss += details['main_loss'].mean().item()
        total_ranking_loss += details['ranking_loss'].mean().item()
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(details['loss'])
            else:
                scheduler.step()

    # Logging
    avg_loss = total_loss / n_batches
    avg_main = total_main_loss / n_batches
    avg_ranking = total_ranking_loss / n_batches

    if run is not None:
        run.log({
            'training/train_loss': avg_loss,
            'training/main_loss': avg_main,
            'training/ranking_loss': avg_ranking,
            'training/epoch': epoch,
        })

    if epoch % config.classifier_guidance.train.print_every == 0:
        elapsed = time.time() - epoch_start
        print(f'======= Epoch {epoch} | Loss: {avg_loss:.4f} | '
              f'Main: {avg_main:.4f} | Ranking: {avg_ranking:.4f} | '
              f'Time: {elapsed:.1f}s =======')

    return total_loss


def train_property_predictor_epoch(
    model, train_loader, optimizer, target_mean, target_std,
    config, device, epoch, scheduler,
    run=None, onmt_generator_wrapper=None,
    old_predictor_model=None, ce_class_weights=None,
):
    """
    Dispatch to the right training function based on predictor_type.

    This is the public entry point called from the main training script.
    """
    predictor_type = config.classifier_guidance.predictor_type

    if predictor_type == 'neural_network':
        return train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            config=config,
            device=device,
            epoch=epoch,
            target_mean=target_mean,
            target_std=target_std,
            scheduler=scheduler,
            run=run,
            onmt_generator_wrapper=onmt_generator_wrapper,
            ce_class_weights=ce_class_weights,
        )
    elif predictor_type == 'encoderdecoder_classifier':
        # Keep existing function as-is for now
        return train_encoderdecoder_classifier_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            target_mean=target_mean,
            target_std=target_std,
            config=config,
            device=device,
            epoch=epoch,
            scheduler=scheduler,
            run=run,
            onmt_generator_wrapper=onmt_generator_wrapper,
        )
    else:
        raise ValueError(f'Invalid predictor type: {predictor_type}')

# ---------------------------------------------------------------------------
# Per-sample metric extraction (the only property-specific part)
# ---------------------------------------------------------------------------

def _extract_reaction_type_metrics(batch_idx, main_loss, ranking_loss_per_batch,
                                   correct_token_pred, value_batch_normalized,
                                   ranking_metrics, batch_size):
    """
    Extract per-sample metrics for reaction type classification.
    Returns a dict of scalar values for one sample.
    """
    return {
        'ce_loss': main_loss[batch_idx].item(),
        'ranking_loss': ranking_loss_per_batch[batch_idx].item(),
        'correct': (torch.argmax(correct_token_pred[batch_idx]) == value_batch_normalized[batch_idx]).float().item(),
        'class_confidence': torch.softmax(correct_token_pred, dim=-1)[
            batch_idx, value_batch_normalized[batch_idx].long()
        ].item(),
        'gap_mean': ranking_metrics['gap_mean'][batch_idx].item(),
        'gap_min': ranking_metrics['gap_min'][batch_idx].item(),
        'gap_max': ranking_metrics['gap_max'][batch_idx].item(),
        'clf_logit_range': ranking_metrics['clf_logit_range'][batch_idx].item(),
        'clf_logit_std': ranking_metrics['clf_logit_std'][batch_idx].item(),
    }


def _extract_tanimoto_metrics(batch_idx, main_loss, ranking_loss_per_batch,
                              correct_token_pred, value_batch_normalized,
                              ranking_metrics, batch_size):
    """
    Extract per-sample metrics for tanimoto similarity regression.
    Returns a dict of scalar values for one sample.
    """
    metrics = {
        'mse_loss': main_loss[batch_idx].item(),
        'ranking_loss': ranking_loss_per_batch[batch_idx].item(),
    }
    # ranking_metrics may be empty when ranking loss is disabled
    if ranking_metrics:
        metrics.update({
            'gap_mean': ranking_metrics['gap_mean'][batch_idx].item(),
            'gap_min': ranking_metrics['gap_min'][batch_idx].item(),
            'gap_max': ranking_metrics['gap_max'][batch_idx].item(),
        })
    return metrics


METRIC_EXTRACTORS = {
    'reaction_type': _extract_reaction_type_metrics,
    'tanimoto': _extract_tanimoto_metrics,
}


# ---------------------------------------------------------------------------
# Bin key construction (determines the nesting structure of results)
# ---------------------------------------------------------------------------

def _get_bin_key_reaction_type(completion_bin, value):
    """Reaction type: bin by (completion%, class). Returns (bin, class) or None."""
    return (completion_bin, int(value))


def _get_bin_key_tanimoto(completion_bin, value):
    """Tanimoto: bin by completion% only. Returns (bin,) or None."""
    return (completion_bin,)


BIN_KEY_FNS = {
    'reaction_type': _get_bin_key_reaction_type,
    'tanimoto': _get_bin_key_tanimoto,
}


# ---------------------------------------------------------------------------
# Shared evaluation loop
# ---------------------------------------------------------------------------

def _find_completion_bin(seq_len, full_len, bins):
    """Return the matching bin tuple, or None if no bin matches."""
    completion_pct = seq_len / full_len * 100
    for b in bins:
        if b[0] <= completion_pct < b[1]:
            return b
    return None


def _aggregate_bin_results(bin_results):
    """Average all metric lists in the bin_results dict."""
    aggregated = {}
    for key, metric_lists in bin_results.items():
        if not metric_lists:
            aggregated[key] = {}
            continue

        # metric_lists is a list of dicts, each with the same keys
        metric_names = metric_lists[0].keys()
        n = len(metric_lists)
        aggregated[key] = {
            name: sum(d[name] for d in metric_lists) / n
            for name in metric_names
        }
        aggregated[key]['count'] = n
    return aggregated


def _reformat_to_expected_structure(aggregated, property_type):
    """
    Reshape flat {(bin, class): metrics} or {(bin,): metrics} into
    the nested structure the logging code expects:
        reaction_type: {bin: {class: metrics}}
        tanimoto:      {bin: metrics}
    """
    if property_type == 'tanimoto':
        return {key[0]: val for key, val in aggregated.items()}
    else:
        result = {}
        for (completion_bin, cls), metrics in aggregated.items():
            if completion_bin not in result:
                result[completion_bin] = {}
            result[completion_bin][cls] = metrics
        return result

def stratified_evaluation_encoder_only(
    config, epoch, model, dataloader, run, device,
    target_mean, target_std,
    pad_idx=1,
    onmt_generator_wrapper=None,
    ce_class_weights=None,
):
    bins = [(0, 20), (40, 60), (80, 100)]
    property_type = config.classifier_guidance.property
    extract_metrics = METRIC_EXTRACTORS[property_type]
    get_bin_key = BIN_KEY_FNS[property_type]
    if property_type == 'reaction_type':
        classes = [int(c) for c in config.classifier_guidance.train.val_classes.split('c')]
        all_keys = [(b, c) for b in bins for c in classes]
    else:
        all_keys = [(b,) for b in bins]
    bin_results = {key: [] for key in all_keys}
    model.eval()
    with torch.no_grad():
        for batch in dataloader:                          # <-- changed
            b = unpack_batch(batch)                       # <-- changed
            details = run_model_forward_and_loss(
                config=config,
                model=model,
                onmt_generator_wrapper=onmt_generator_wrapper,
                target_mean=target_mean,
                target_std=target_std,
                reactant_batch=b['reactant_batch'],
                product_batch=b['product_batch'],
                conditional_batch=b['conditional_batch'],  # None for reaction_type
                value_batch=b['value_batch'],
                full_length_batch=b['full_length_batch'],
                tgt_length_batch=b['tgt_length_batch'],
                device=device,
                compute_ranking=config.classifier_guidance.eval.with_ranking_loss,
                return_details=True,
                ce_class_weights=ce_class_weights,
            )
            batch_size = b['reactant_batch'].shape[0]         # <-- changed
            ranking_loss_per_batch = details['ranking_loss'].reshape(batch_size, -1).mean(dim=-1)
            for b_idx in range(batch_size):
                full_len = b['full_length_batch'][b_idx].item()   # <-- changed
                seq_len = b['tgt_length_batch'][b_idx].item()     # <-- changed
                value = b['value_batch'][b_idx].item()
                completion_bin = _find_completion_bin(seq_len, full_len, bins)
                if completion_bin is None:
                    continue
                bin_key = get_bin_key(completion_bin, value)
                if bin_key not in bin_results:
                    continue
                sample_metrics = extract_metrics(
                    b_idx, details['main_loss'], ranking_loss_per_batch,
                    details['predictions'], details['targets'],
                    details['ranking_metrics'], batch_size,
                )
                bin_results[bin_key].append(sample_metrics)
    aggregated = _aggregate_bin_results(bin_results)
    return _reformat_to_expected_structure(aggregated, property_type)

def train_property_predictor_epoch_OLD(
    model,
    train_loader,
    optimizer,
    target_mean,
    target_std,
    config,
    device,
    epoch,
    scheduler,
    run=None,
    onmt_generator_wrapper=None,
    old_predictor_model=None,
    ce_class_weights=None
):
    '''
        train property predictor epoch
    '''
    if config.classifier_guidance.predictor_type=='neural_network':
        return train_classifier_only_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            target_mean=target_mean,
            target_std=target_std,
            config=config,
            device=device,
            epoch=epoch,
            scheduler=scheduler,
            run=run,
            onmt_generator_wrapper=onmt_generator_wrapper,
            ce_class_weights=ce_class_weights
        )
    elif config.classifier_guidance.predictor_type=='encoderdecoder_classifier':
        return train_encoderdecoder_classifier_epoch(
            model=model, 
            train_loader=train_loader, 
            optimizer=optimizer, 
            target_mean=target_mean, 
            target_std=target_std, 
            config=config, 
            device=device, 
            epoch=epoch, 
            scheduler=scheduler, 
            run=run,
            onmt_generator_wrapper=onmt_generator_wrapper
        )
    else:
        raise ValueError(f'Invalid predictor type: {config.classifier_guidance.predictor_type}')

def get_separator(
    config
):
    vocab = get_vocab_from_trained_model(config.classifier_guidance.onmt_checkpoint_path)
    token_to_idx = {token: idx for idx, token in enumerate(vocab)}
    unk_idx = vocab.index('<unk>')
    separator_idx = [token_to_idx.get(token, unk_idx) for token in smi_tokenizer(config.classifier_guidance.dataset.separator)[0].split(' ')]
    return separator_idx

def augment_and_combine_sequences(
    config,
    wrong_topk_last_tokens,
    correct_tokens,
    tgt_length,
    reactant_batch,
    product_batch
):
    '''
        augment and combine sequences
    '''
    k = config.classifier_guidance.train.top_k_negatives
    all_last_tokens = torch.cat([correct_tokens.unsqueeze(1), wrong_topk_last_tokens], dim=-1)
    aug_reactant_batch = reactant_batch.repeat_interleave(k+1, 0)
    new_batch_size = aug_reactant_batch.shape[0]
    aug_tgt_idx = tgt_length.repeat_interleave(k+1)-1
    aug_reactant_batch[torch.arange(new_batch_size), aug_tgt_idx] = all_last_tokens.flatten()
    if config.classifier_guidance.with_product:
        aug_product_batch = product_batch.repeat_interleave(k+1, dim=0)
        separator_idx = get_separator(config)[0]
        aug_separator_batch = torch.tensor(separator_idx).repeat(aug_product_batch.shape[0], 1).to(device)
        separated_product_batch = torch.cat([aug_separator_batch, aug_product_batch], dim=-1)
        # mask for blank token in reactant_batch
        reactant_batch_without_blank = mask_blank_tokens(config, aug_reactant_batch, separated_product_batch)
        #return torch.cat([reactant_batch_without_blank, separated_product_batch], dim=-1)
        return reactant_batch_without_blank
    else:
        return aug_reactant_batch

def get_classifier_scores(
    config,
    reactant_batch,
    product_batch,
    old_predictor_model=None
):
    '''
        get classifier scores
    '''
    old_predictor_model.eval()
    # TODO: augment both sequences with vocab size next tokens
    combined_sequences = augment_and_combine_sequences(
        config=config,
        reactant_batch=reactant_batch,
        product_batch=product_batch
    )
    with torch.no_grad():
        if config.classifier_guidance.predictor_type=='neural_network':
            classifier_logits = old_predictor_model(combined_sequences)
        else:
            raise ValueError(f'Invalid predictor type: {config.classifier_guidance.predictor_type}')
    return classifier_logits

def get_mask_token(
    batch_size,
    correct_tokens,
    vocab_size
):
    correct_token_mask = torch.zeros(batch_size, vocab_size).long().to(device)
    correct_token_mask[torch.arange(batch_size), correct_tokens] = 1
    assert (correct_token_mask.sum(dim=-1)==1).all(), f'There is more than one correct token for some batches.'
    assert (correct_token_mask.argmax(dim=-1)==correct_tokens).all(), f'The correct tokens are not given value 1 in some batches.'  
    return correct_token_mask

def check_augmented_sequences(
    config,
    augmented_sequences,
    reactant_batch
):
    '''
        check augmented sequences
    '''
    batch_size = reactant_batch.shape[0]
    k = config.classifier_guidance.train.top_k_negatives
    separator_idx = get_separator(config)[0]
    first_augmented_sequence = augmented_sequences.reshape(batch_size, k+1, -1)[0][0]
    sep_idx = torch.where(first_augmented_sequence==separator_idx)[0][0]
    first_aug_reactant = first_augmented_sequence[:sep_idx]
    assert first_aug_reactant.tolist()==reactant_batch[0].tolist(), f'The augmented reactant is not the same as the original reactant.'
    # TODO: add more checks?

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
    if (final_batch[:,-1]==1).all(): # if all last tokens are padding, cut off to the longest sequence
        first_idx = (final_batch==1).int().argmax(-1).max()
        final_batch = final_batch[:, :first_idx]
    return final_batch

def set_seed(seed):
    """Set seed for reproducibility across all random number generators"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU
        # For deterministic behavior (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def run_model_encoder_only(
    config,
    model,
    onmt_generator_wrapper,
    target_mean, # Assumed to be on device already
    target_std,  # Assumed to be on device already
    reactant_batch,
    product_batch,
    value_batch,
    full_length_batch,
    tgt_length_batch,
    device=None,
    return_separate_losses=False,
    compute_average_loss=True,
    compute_ranking_loss=True,
    ce_class_weights=None
):
    k = config.classifier_guidance.train.top_k_negatives
    # 1. Use non_blocking=True to overlap data transfer with CPU work
    reactant_batch = reactant_batch.to(device, non_blocking=True)
    product_batch = product_batch.to(device, non_blocking=True)
    value_batch = value_batch.to(device, non_blocking=True).float()
    full_length_batch = full_length_batch.to(device, non_blocking=True)
    tgt_length_batch = tgt_length_batch.to(device, non_blocking=True)
    batch_size = reactant_batch.size(0)
    # 2. Normalize value_batch (Ensure mean/std are already on device to avoid overhead)
    if config.classifier_guidance.as_regression:
        value_batch_normalized = (value_batch - target_mean) / target_std
    else:
        value_batch_normalized = value_batch.long()
    targets = value_batch_normalized.squeeze(-1)
    if compute_ranking_loss:
        assert onmt_generator_wrapper is not None, 'ONMT generator wrapper is required for ranking loss'
        # 3. CRITICAL: Generator inference should NOT track gradients.
        # This saves massive amounts of VRAM.
        with torch.no_grad():
            product_src_lengths = (product_batch != 1).sum(dim=1)
            correct_tokens = reactant_batch[torch.arange(batch_size, device=device), tgt_length_batch - 1].long()
            onmt_logits = onmt_generator_wrapper.get_all_position_logits(
                src_tensor=product_batch,
                tgt_tensor=reactant_batch,
                src_lengths=product_src_lengths
            )
            vocab_size = onmt_logits.shape[-1]
            # if len(seq)==n, prediction outputs n-1, and last predicted idx at n-2
            last_indices = (tgt_length_batch - 2).clamp(min=0).long()
            batch_indices = torch.arange(batch_size, device=device)
            # Extract only the logits we need
            last_logits = onmt_logits[batch_indices, last_indices, :]
            # Masking and Top-K logic
            correct_token_mask = get_mask_token(batch_size, correct_tokens, vocab_size)
            # logits used to determine the best wrong tokens
            order_logits = last_logits.clone()
            order_logits[correct_token_mask.bool()] = -float('inf')
            _, wrong_topk_indices = order_logits.topk(k, dim=-1)
            assert (wrong_topk_indices!=correct_tokens.unsqueeze(1)).all(), f'The correct tokens are in the topk.'
            # collect generator logits for the ranking loss later
            all_last_tokens = torch.cat([correct_tokens.unsqueeze(1), wrong_topk_indices], dim=-1)
            all_last_logits = torch.gather(last_logits, dim=-1, index=all_last_tokens)
            # Sequence augmentation often involves large tensor concatenations
            augmented_sequences = augment_and_combine_sequences(
                config=config,
                tgt_length=tgt_length_batch,
                wrong_topk_last_tokens=wrong_topk_indices,
                correct_tokens=correct_tokens,
                reactant_batch=reactant_batch,
                product_batch=product_batch
            )
        # 4. Main model forward pass (Gradients ARE tracked here)
        pred = model(augmented_sequences)
        num_classes = pred.shape[-1]
        # getting correct token logits for cross entropy loss
        reshaped_pred = pred.view(batch_size, k+1, num_classes)
        correct_token_pred = reshaped_pred[:, 0, :]
        # we care about the logits for the ground truth class specifically
        if config.classifier_guidance.property=='reaction_type':
            # Gathering class logits for ranking
            # targets is (batch_size,), we need it to match (batch_size, k+1)
            expanded_targets = targets.view(batch_size, 1, 1).expand(-1, k+1, 1)
            class_logits = torch.gather(reshaped_pred, dim=-1, index=expanded_targets).squeeze(-1)
        elif config.classifier_guidance.property=='tanimoto':
            class_logits = pred.view(batch_size, k+1)*config.classifier_guidance.train.tanimoto_logits_weight
        else:
            raise ValueError(f'Invalid loss function: {config.classifier_guidance.train.loss}')
        # combine logits
        combined_logits = all_last_logits + class_logits
        # renormalize logits
        combined_logits = combined_logits - torch.logsumexp(combined_logits, dim=-1, keepdim=True)
        combined_logits = torch.nan_to_num(combined_logits, neginf=-1e9) # -float('inf') can sometimes be unstable
        correct_combined_logits = combined_logits[:, :1]
        other_combined_logits = combined_logits[:, 1:]
    else:
        # if config.classifier_guidance.with_product:
        #     separator_idx = get_separator(config)[0]
        #     separator_batch = torch.tensor(separator_idx).repeat(reactant_batch.shape[0], 1).to(device)
        #     separated_product_batch = torch.cat([separator_batch, product_batch], dim=-1)
        #     # mask for blank token in reactant_batch
        #     concat_reactant_batch = mask_blank_tokens(config, reactant_batch, separated_product_batch)
        #     #concat_reactant_batch = torch.cat([reactant_batch_without_blank, separated_product_batch], dim=-1)
        # else:
        #concat_reactant_batch = reactant_batch
        #print(reactant_batch.shape)
        #print(f'reactant_batch: {reactant_batch[0,...]}')
        pred = model(reactant_batch)
        correct_token_pred = pred
        correct_combined_logits = None
        other_combined_logits = None
    # 5. Loss Computations
    if config.classifier_guidance.train.loss=='ce':
        main_loss = compute_ce_loss(config, correct_token_pred, targets, ce_class_weights)
    elif config.classifier_guidance.train.loss=='mse':
        main_loss = F.mse_loss(correct_token_pred.squeeze(-1), targets, reduction='none')
    else:
        raise ValueError(f'Invalid loss function: {config.classifier_guidance.train.loss}')
    if compute_ranking_loss:
        ranking_loss, ranking_metrics = margin_ranking_loss(config, correct_combined_logits, other_combined_logits, classifier_logits=correct_token_pred)
        # Average ranking loss per sample
        loss = config.classifier_guidance.train.ce_weight * main_loss + config.classifier_guidance.train.ranking_weight * ranking_loss.mean(dim=-1)
    else:
        ranking_loss = torch.zeros(batch_size, device=device)
        loss = main_loss
        ranking_metrics = {}
    if compute_average_loss:
        if config.classifier_guidance.train.weighted_loss:
            weights = (tgt_length_batch / full_length_batch.squeeze(-1))
            loss = (loss * weights).sum() / weights.sum()
        else:
            loss = loss.mean()
    return (loss, main_loss, ranking_loss, correct_token_pred, value_batch_normalized, ranking_metrics) if return_separate_losses else loss

def train_classifier_only_epoch(
    model,
    train_loader,
    optimizer,
    target_mean,
    target_std,
    config,
    device,
    epoch,
    scheduler,
    onmt_generator_wrapper=None,
    run=None,
    ce_class_weights=None
):
    total_loss = 0
    total_main_loss = 0
    total_ranking_loss = 0
    epoch_start = time.time()
    # Initialize the GradScaler for FP16 training
    scaler = GradScaler()
    # Pre-move constants to device to avoid transfer overhead inside the loop
    if target_mean is not None:
        target_mean = target_mean.to(device)
    if target_std is not None:
        target_std = target_std.to(device)
    model.train()
    for reactant_batch, product_batch, value_batch, full_length_batch, tgt_length_batch in train_loader:
        optimizer.zero_grad() # Slightly faster than zero_grad()
        # Runs the forward pass in mixed precision
        #with autocast():
        loss, main_loss, ranking_loss, _, _, _ = run_model_encoder_only(
            config=config,
            model=model,
            onmt_generator_wrapper=onmt_generator_wrapper,
            target_mean=target_mean,
            target_std=target_std,
            reactant_batch=reactant_batch,
            product_batch=product_batch,
            value_batch=value_batch,
            full_length_batch=full_length_batch,
            tgt_length_batch=tgt_length_batch,
            device=device,
            compute_average_loss=True,
            return_separate_losses=True,
            compute_ranking_loss=config.classifier_guidance.train.with_ranking_loss,
            ce_class_weights=ce_class_weights
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        # # Scales loss and calls backward() to create scaled gradients
        # scaler.scale(loss).backward()
        # # Unscales gradients and clips them
        # scaler.unscale_(optimizer)
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # # Step optimizer and update scaler
        # scaler.step(optimizer)
        # scaler.update()
        total_loss += loss.item()
        total_main_loss += main_loss.mean().item()
        total_ranking_loss += ranking_loss.mean().item()
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(loss)
            else:
                scheduler.step()
    if run is not None:
        run.log({'training/train_loss': total_loss / len(train_loader)})
        run.log({'training/main_loss': total_main_loss / len(train_loader)})
        run.log({'training/ranking_loss': total_ranking_loss / len(train_loader)})
        run.log({'training/epoch': epoch})
    if epoch % config.classifier_guidance.train.print_every == 0:
        print(f'======= Train Loss: {total_loss / len(train_loader)}, CE/MSE Loss: {total_main_loss / len(train_loader)}, Ranking Loss: {total_ranking_loss / len(train_loader)} for epoch {epoch}, time: {time.time() - epoch_start} =======')
    return total_loss

def get_topk_tokens_encoder_only(config, onmt_logits, reactant_batch):
    '''
        get top-k tokens from logits
    '''
    k = config.classifier_guidance.train.top_k_negatives
    _, top_k_tokens = onmt_logits.topk(k+1, dim=-1)  # (batch_size, k+1)
    batch_size = top_k_tokens.shape[0]
    correct_tokens = reactant_batch[:, -1]  # (batch_size)
    correct_expanded = correct_tokens.unsqueeze(-1)  # (batch_size, 1)
    # Find if/where correct token appears in top-k
    # correct_expanded gets broadcasted to (batch_size, num_positions, k+1) implicitly
    matches = (top_k_tokens==correct_expanded)  # (batch_size, k+1)
    has_match = matches.any(dim=-1)  # (batch_size,)
    match_idx = matches.float().argmax(dim=-1)  # (batch_size,)
    # check that the identified correct tokens are correctly picked
    # assert_topk_tokens = top_k_tokens.flatten(0,1)[torch.arange(match_idx.shape[0]), torch.arange(match_idx.shape[1]), match_idx.squeeze()][:, has_match.squeeze()]
    # assert_correct_expanded = correct_expanded.flatten(0,1)[has_match.squeeze()]
    # assert (assert_topk_tokens.squeeze()==assert_correct_expanded.squeeze()).all(), 'Problem with identifying the correct token in the topk.'
    # Build indices to gather k tokens, skipping the match if present
    base_idx = torch.arange(k, device=top_k_tokens.device).view(1, k).expand(batch_size, k)
    # if the partial sequence has a math in the topk, shift the topk tokens considered by 1
    shift = (base_idx >= match_idx.unsqueeze(-1)) & has_match.unsqueeze(-1)
    gather_idx = base_idx + shift.long()
    negatives = top_k_tokens.gather(dim=-1, index=gather_idx)  # (batch_size, num_positions, k)
    # Final: correct token first, then k negatives
    top_k_with_correct = torch.cat([correct_expanded, negatives], dim=-1)  # (batch_size, num_positions, k+1)
    assert (top_k_with_correct[...,0]==correct_tokens).all(), f'The first token is not the correct token.'
    # drop last token because we took one too many to account for correct token present in topk
    return top_k_with_correct[...,:-1]


def get_topk_tokens(config, onmt_logits, reactant_batch, encoder_only=False):
    '''
        get top-k tokens from logits
    '''
    k = config.classifier_guidance.train.top_k_negatives
    _, top_k_tokens = onmt_logits.topk(k+1, dim=-1)  # (batch_size, num_positions, k+1)
    batch_size, num_positions = top_k_tokens.shape[:2]
    if encoder_only:
        correct_tokens = reactant_batch[:, -1]  # (batch_size, num_positions)
    else:
        correct_tokens = reactant_batch[:, 1:]  # (batch_size, num_positions)
    correct_expanded = correct_tokens.unsqueeze(-1)  # (batch_size, num_positions, 1)
    # Find if/where correct token appears in top-k
    # correct_expanded gets broadcasted to (batch_size, num_positions, k+1) implicitly
    matches = (top_k_tokens==correct_expanded)  # (batch_size, num_positions, k+1)
    has_match = matches.any(dim=-1)  # (batch_size, num_positions)
    match_idx = matches.float().argmax(dim=-1)  # (batch_size, num_positions)
    # check that the identified correct tokens are correctly picked
    # assert_topk_tokens = top_k_tokens.flatten(0,1)[torch.arange(match_idx.shape[0]), torch.arange(match_idx.shape[1]), match_idx.squeeze()][:, has_match.squeeze()]
    # assert_correct_expanded = correct_expanded.flatten(0,1)[has_match.squeeze()]
    # assert (assert_topk_tokens.squeeze()==assert_correct_expanded.squeeze()).all(), 'Problem with identifying the correct token in the topk.'
    # Build indices to gather k tokens, skipping the match if present
    base_idx = torch.arange(k, device=top_k_tokens.device).view(1, 1, k).expand(batch_size, num_positions, k)
    # if the partial sequence has a math in the topk, shift the topk tokens considered by 1
    shift = (base_idx >= match_idx.unsqueeze(-1)) & has_match.unsqueeze(-1)
    gather_idx = base_idx + shift.long()
    negatives = top_k_tokens.gather(dim=-1, index=gather_idx)  # (batch_size, num_positions, k)
    # Final: correct token first, then k negatives
    top_k_with_correct = torch.cat([correct_expanded, negatives], dim=-1)  # (batch_size, num_positions, k+1)
    assert (top_k_with_correct[...,0]==correct_tokens).all(), f'The first token is not the correct token.'
    # drop last token because we took one too many to account for correct token present in topk
    return top_k_with_correct[...,:-1]

def augment_reactant_batch(
    reactant_batch, 
    top_k_tokens
):
    '''
        augment reactant_batch with top-k tokens
    '''
    # repeat the reactant_batch to get sequential autoregressive partial sequences
    # NOTE: diagonal=1 skips the first token of the reactant_batch (i.e. start token)
    augmented_reactant_batch = torch.tril(reactant_batch.unsqueeze(1).repeat(1, reactant_batch.shape[1]-1, 1), diagonal=1) # (batch_size, seq_len, seq_len)
    # replace triangular filler value with padding token
    augmented_reactant_batch[augmented_reactant_batch==0] = 1
    # repeat the sequence to replace the last token with the top-k predictions
    # augmented_reactant_batch = augmented_reactant_batch.repeat_interleave(top_k_tokens.shape[-1], dim=1)
    # find the index of the token to replace
    last_idx = (augmented_reactant_batch!=1).int().argmin(-1).unsqueeze(-1)
    # identify unique positions (non-duplicate padding rows)
    last_idx_squeezed = last_idx.squeeze(-1)  # (batch_size, seq_len * top_k)
    shifted = torch.roll(last_idx_squeezed, 1, dims=1)
    shifted[:, 0] = -1
    unique_mask = last_idx_squeezed != shifted  # (batch_size, seq_len * top_k)
    augmented_reactant_batch = augmented_reactant_batch.repeat_interleave(top_k_tokens.shape[-1], dim=1)
    last_idx = last_idx.repeat_interleave(top_k_tokens.shape[-1], dim=1)
    unique_mask = unique_mask.repeat_interleave(top_k_tokens.shape[-1], dim=1)
    augmented_reactant_batch = augmented_reactant_batch.scatter_(2, last_idx, top_k_tokens.flatten(-2).unsqueeze(-1))
    first_token_mask = torch.zeros_like(augmented_reactant_batch).bool().reshape(
        augmented_reactant_batch.shape[0], 
        -1, 
        top_k_tokens.shape[-1], 
        augmented_reactant_batch.shape[-1]
    )
    first_token_mask[..., 0, :] = True
    return augmented_reactant_batch, unique_mask, first_token_mask

def train_encoderdecoder_classifier_epoch(
    model,
    train_loader,
    optimizer,
    target_mean,
    target_std,
    config,
    device,
    epoch,
    scheduler,
    run=None,
    onmt_generator_wrapper=None
):
    '''
        train property predictor epoch
    '''
    total_loss = 0
    epoch_start = time.time()
    model.train()
    for reactant_batch, product_batch, value_batch, full_length_batch, tgt_length_batch in train_loader:
        optimizer.zero_grad()
        reactant_batch = reactant_batch.to(device)
        product_batch = product_batch.to(device)
        value_batch = value_batch.to(device).float()
        full_length_batch = full_length_batch.to(device)
        tgt_length_batch = tgt_length_batch.to(device)
        # TODO: obtain output for ranking loss
        if onmt_generator_wrapper is not None:
            product_src_lengths = (product_batch != 1).sum(dim=1)
            onmt_logits = onmt_generator_wrapper.get_all_position_logits(
                src_tensor=product_batch, 
                tgt_tensor=reactant_batch, 
                src_lengths=product_src_lengths
            ) # (batch_size, seq_len-1, vocab_size)
            # run on an augmented reactant_batch
            # get top-k token from onmt_logits
            top_k_tokens = get_topk_tokens(
                config=config,
                onmt_logits=onmt_logits,
                reactant_batch=reactant_batch
            )
            token_onmt_logits = torch.gather(onmt_logits, -1, top_k_tokens)
            # augment reactant_batch with top-k tokens
            augmented_reactant_batch, unique_mask, first_token_mask = augment_reactant_batch(
                reactant_batch=reactant_batch, 
                top_k_tokens=top_k_tokens
            )
            augmented_product_batch = product_batch.unsqueeze(1).repeat_interleave(augmented_reactant_batch.shape[1], dim=1)
            # flatten the batch and the augmented partial sequences
            augmented_product_batch = augmented_product_batch.reshape(-1, augmented_product_batch.shape[-1])
            augmented_reactant_batch = augmented_reactant_batch.reshape(-1, augmented_reactant_batch.shape[-1])
            unique_mask_flat = unique_mask.reshape(-1)
            token_onmt_logits = token_onmt_logits.reshape(-1)
            first_token_mask = first_token_mask.reshape(-1, first_token_mask.shape[-1])
            # filter out duplicates
            augmented_product_batch = augmented_product_batch[unique_mask_flat]
            augmented_reactant_batch = augmented_reactant_batch[unique_mask_flat]
            token_onmt_logits = token_onmt_logits[unique_mask_flat]
            first_token_mask = first_token_mask[unique_mask_flat]
            # run the model on the augmented reactant_batch
            pred = model(product=augmented_product_batch, reactants=augmented_reactant_batch, return_all_positions=False)
        else:
            pred = model(product=product_batch, reactants=reactant_batch, return_all_positions=True)
            token_onmt_logits = None
            top_k_tokens = None
            first_token_mask = None
        if config.classifier_guidance.as_regression:
            value_batch_normalized = (value_batch-target_mean.to(device))/target_std.to(device)
        else:
            value_batch_normalized = value_batch
        if onmt_generator_wrapper:
            # -1 to remove the first token
            targets = value_batch_normalized.long().squeeze(-1)  # (batch_size,)
            targets_expanded = targets.repeat_interleave(tgt_length_batch-1, dim=-1).unsqueeze(1)  # (batch, seq_len)
            targets_flat = targets_expanded.reshape(-1)  # (batch*seq_len,)
            logits_flat = pred.reshape(-1, pred.shape[-1])  # (batch*seq_len, num_classes)
        else:
            targets_flat = value_batch_normalized.repeat_interleave(pred.shape[1], dim=-1).reshape(-1)
            logits_flat = pred.reshape(-1, pred.shape[-1])  # (batch*seq_len, num_classes)
        # Compute per-position loss: (batch, seq_len)
        loss = compute_loss(
            config=config,
            pred=logits_flat,
            tgt_length_batch=tgt_length_batch,
            full_length_batch=full_length_batch,
            value_batch_normalized=targets_flat,
            device=device,
            token_onmt_logits=token_onmt_logits,
            top_k_with_correct=top_k_tokens,
            first_token_mask=first_token_mask
        )
        total_loss += loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
            scheduler.step()
    if run is not None:
        run.log({'training/train_loss': total_loss / len(train_loader)})
        run.log({'training/epoch': epoch})
    if epoch % config.classifier_guidance.train.print_every == 0:
        print(f'======= Train Loss: {total_loss / len(train_loader)} for epoch {epoch}, time: {time.time() - epoch_start} =======')
    return total_loss

def construct_old_predictor_model(config, vocab_size):
    '''
        construct old predictor model
    '''
    model = PropertyPredictor(config, vocab_size)
    path = os.path.join(PROJECT_ROOT,
                        'checkpoints',
                        config.classifier_guidance.train.old_predictor_checkpoint_path)
    print(f'======= loading old predictor checkpoint from {path}')
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model

def seed_worker(worker_id):
    # Base seed from the main process
    base_seed = torch.initial_seed() % 2**32
    # Create a unique seed for this specific worker
    worker_seed = base_seed + worker_id
    
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def _save_normalization_stats(config, target_mean, target_std):
    """Save regression normalization stats to disk."""
    save_dir = os.path.join(
        PROJECT_ROOT, 'data', 'predictors',
        config.classifier_guidance.property,
        str(config.classifier_guidance.dataset.dataset_name),
    )
    os.makedirs(save_dir, exist_ok=True)
    torch.save(target_mean, os.path.join(save_dir, 'target_mean.pt'))
    torch.save(target_std, os.path.join(save_dir, 'target_std.pt'))

def _build_dataloader(dataset, batch_sizes, config, shuffle):
    """Build a DataLoader with bucket batching. Avoids duplicating sampler code."""
    if config.classifier_guidance.train.curriculum_learning:
        sampler = CurriculumBucketBatchSampler(
            dataset=dataset,
            batch_sizes=batch_sizes,
            num_buckets=config.classifier_guidance.dataset.num_buckets,
            shuffle=shuffle,
            seed=getattr(config.classifier_guidance.train, 'seed', None),
            rank=0, num_replicas=1,
        )
    else:
        sampler = DistributedBucketBatchSampler(
            dataset=dataset,
            batch_sizes=batch_sizes,
            num_buckets=config.classifier_guidance.dataset.num_buckets,
            shuffle=shuffle,
            rank=0, num_replicas=1,
        )
    num_workers = config.classifier_guidance.dataset.num_workers
    return DataLoader(
        dataset=dataset,
        batch_sampler=sampler,
        collate_fn=partial(collate_fn, pad_idx=dataset.pad_idx),
        prefetch_factor=(config.classifier_guidance.dataset.prefetch_factor
                         if num_workers > 0 else None),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
    )

def get_data_loaders(config, jitter=1e-8):
    """
    Build train and val DataLoaders.

    Returns:
        (train_loader, val_loader, target_mean, target_std, ce_class_weights)
    """
    train_df, val_df = load_data(config)
    # Binary classifier conversion
    if config.classifier_guidance.model.binary_classifier:
        wrong_cls = config.classifier_guidance.dataset.wrong_token_class
        assert wrong_cls is not None
        assert train_df['property'].nunique() == 2
        assert val_df['property'].nunique() == 2
        train_df['property'] = (train_df['property'] != wrong_cls).astype(int)
        val_df['property'] = (val_df['property'] != wrong_cls).astype(int)
    print(f'Data sizes: train: {len(train_df)}, val: {len(val_df)}')
    # Build datasets
    train_dataset, val_dataset = _build_datasets(config, train_df, val_df)
    # CE class weights
    if (config.classifier_guidance.train.loss == 'ce'
            and config.classifier_guidance.train.use_ce_class_weights):
        ce_class_weights = compute_class_weights(
            train_df,
            num_classes=config.classifier_guidance.model.num_classes,
            wrong_token_class=config.classifier_guidance.dataset.wrong_token_class,
            device=device,
        )
    else:
        ce_class_weights = None
    # Build loaders
    train_loader = _build_dataloader(
        train_dataset,
        config.classifier_guidance.dataset.batch_sizes,
        config, shuffle=True,
    )
    val_loader = _build_dataloader(
        val_dataset,
        config.classifier_guidance.dataset.val_batch_sizes,
        config, shuffle=False,
    )
    # Regression normalization stats
    if config.classifier_guidance.as_regression:
        target_mean = torch.tensor(train_df['property'].mean(), device='cpu')
        target_std = torch.tensor(train_df['property'].std(), device='cpu') + jitter
        _save_normalization_stats(config, target_mean, target_std)
    else:
        target_mean = None
        target_std = None
    return train_loader, val_loader, target_mean, target_std, ce_class_weights

def _build_datasets(config, train_df, val_df):
    """
    Construct MoleculeDataset for train and val.

    The only property-specific logic: tanimoto data includes the
    conditional precursor column.
    """
    start_time = time.time()
    cfg = config.classifier_guidance
    is_tanimoto = cfg.property == 'tanimoto'
    # Common kwargs shared by train and val
    def make_dataset(df):
        kwargs = dict(
            properties=df['property'].to_list(),
            full_lengths=df['full_length'].to_list(),
            config=config,
        )
        if cfg.dataset.old_columns:
            kwargs['sequences'] = df['rxn'].to_list()
        else:
            kwargs['sequences'] = df['reactant'].to_list()
            kwargs['product_sequences'] = df['product'].to_list()
        # Tanimoto: add the conditional precursor
        if is_tanimoto and 'true_most_similar_reactants' in df.columns:
            kwargs['conditional_sequences'] = df['true_most_similar_reactants'].to_list()
        return MoleculeDataset(**kwargs)
    train_dataset = make_dataset(train_df)
    val_dataset = make_dataset(val_df)
    print(f'Loaded datasets: train={len(train_dataset)}, val={len(val_dataset)} '
          f'in {time.time() - start_time:.1f}s')
    return train_dataset, val_dataset

def get_data_loaders_OLD(config, jitter=1e-8):
    '''
        get data loaders
    '''
    train_df, val_df = load_data(config)
    if config.classifier_guidance.model.binary_classifier:
        print(f'Converting property for binary classifier...')
        assert train_df['property'].nunique()==2, 'Binary classifier requires 2 unique properties in train data'
        assert val_df['property'].nunique()==2, 'Binary classifier requires 2 unique properties in val data'
        assert config.classifier_guidance.dataset.wrong_token_class is not None, 'Wrong token class must be specified for binary classifier'
        train_df['property'] = (train_df['property'] != config.classifier_guidance.dataset.wrong_token_class).astype(int)
        val_df['property'] = (val_df['property'] != config.classifier_guidance.dataset.wrong_token_class).astype(int)
    print(f'Data sizes: train: {len(train_df)}, val: {len(val_df)}')
    if config.classifier_guidance.predictor_type=='neural_network':
        start_time = time.time()
        print(f'config.classifier_guidance.dataset.old_columns {config.classifier_guidance.dataset.old_columns}')
        if config.classifier_guidance.dataset.old_columns:
            # train_df = train_df[~train_df['rxn'].str.contains('<s>>>')]
            # complete_reactant_sequences = train_df[train_df['rxn'].str.contains('</s>')]['rxn'].apply(lambda x: '<s>'+x.split('<s>')[1].split('</s>')[0].split('>>')[0]).tolist()
            # reactant_sequences = train_df['rxn'].apply(lambda x: '<s>'+x.split('<s>')[1].split('</s>')[0].split('>>')[0])
            # reactant_sequences = reactant_sequences.apply(lambda x: x+'</s>' if x in complete_reactant_sequences else x)
            # product_sequences = train_df['rxn'].apply(lambda x: x.split('<s>')[1].split('</s>')[1].split('>>')[1] if '</s>' in x else x.split('<s>')[1].split('>>')[1])
            train_dataset = MoleculeDataset(sequences=train_df['rxn'].to_list(),
                                            properties=train_df['property'].to_list(),
                                            full_lengths=train_df['full_length'].to_list(),
                                            config=config)
            # val_df = val_df[~val_df['rxn'].str.contains('<s>>>')]
            # reactant_sequences = val_df['rxn'].apply(lambda x: x.split('<s>')[1].split('</s>')[0].split('>>')[0])
            # product_sequences = val_df['rxn'].apply(lambda x: x.split('<s>')[1].split('</s>')[1].split('>>')[1] if '</s>' in x else x.split('<s>')[1].split('>>')[1])
            val_dataset = MoleculeDataset(sequences=val_df['rxn'].to_list(),
                                          properties=val_df['property'].to_list(),
                                          full_lengths=val_df['full_length'].to_list(),
                                          config=config)
            print(f'done loading train and val datasets of size {len(train_dataset)} and {len(val_dataset)}')
            print(f'Time taken to load data: {time.time() - start_time}')
        else:
            train_dataset = MoleculeDataset(sequences=train_df['reactant'].to_list(),
                                            product_sequences=train_df['product'].to_list(),
                                            properties=train_df['property'].to_list(),
                                            full_lengths=train_df['full_length'].to_list(),
                                            config=config)
            val_dataset = MoleculeDataset(sequences=val_df['reactant'].to_list(),
                                          product_sequences=val_df['product'].to_list(),
                                          properties=val_df['property'].to_list(),
                                          full_lengths=val_df['full_length'].to_list(),
                                          config=config)                    
    elif config.classifier_guidance.predictor_type=='encoderdecoder_classifier':
        train_dataset = MoleculeDataset(sequences=train_df['reactant'].to_list(),
                                        product_sequences=train_df['product'].to_list(),
                                        properties=train_df['property'].to_list(),
                                        full_lengths=train_df['full_length'].to_list(),
                                        config=config)
        val_dataset = MoleculeDataset(sequences=val_df['reactant'].to_list(),
                                      product_sequences=val_df['product'].to_list(),
                                      properties=val_df['property'].to_list(),
                                      full_lengths=val_df['full_length'].to_list(),
                                      config=config)
    else:
        raise ValueError(f'Invalid predictor type: {config.classifier_guidance.predictor_type}')
    
    if config.classifier_guidance.train.loss=='ce' and config.classifier_guidance.train.use_ce_class_weights:
        ce_class_weights = compute_class_weights(
            train_df, 
            num_classes=config.classifier_guidance.model.num_classes, 
            wrong_token_class=config.classifier_guidance.dataset.wrong_token_class, 
            device=device
        )
    else:
        ce_class_weights = None
            ## Create the distributed batch sampler
    if config.classifier_guidance.train.curriculum_learning:
        dist_batch_sampler = CurriculumBucketBatchSampler(
            dataset=train_dataset,
            batch_sizes=config.classifier_guidance.dataset.batch_sizes,  # List of batch sizes for each bucket
            num_buckets=config.classifier_guidance.dataset.num_buckets,
            shuffle=True,
            seed=config.classifier_guidance.train.seed if hasattr(config.classifier_guidance.train, 'seed') else None,
            rank=0,
            num_replicas=1
        )
    else:
        dist_batch_sampler = DistributedBucketBatchSampler(
            dataset=train_dataset,
            batch_sizes=config.classifier_guidance.dataset.batch_sizes,  # List of batch sizes for each bucket
            num_buckets=config.classifier_guidance.dataset.num_buckets,
            shuffle=True,
            rank=0,
            num_replicas=1
        )

    # Create DataLoader with the distributed sampler
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_sampler=dist_batch_sampler,
        collate_fn=partial(collate_fn, pad_idx=train_dataset.pad_idx),
        prefetch_factor=config.classifier_guidance.dataset.prefetch_factor if config.classifier_guidance.dataset.num_workers > 0 else None,
        num_workers=config.classifier_guidance.dataset.num_workers,
        pin_memory=True,
        persistent_workers=True if config.classifier_guidance.dataset.num_workers > 0 else False,
        worker_init_fn=seed_worker
    )
    ## Create the distributed batch sampler
    if config.classifier_guidance.train.curriculum_learning:
        dist_batch_sampler = CurriculumBucketBatchSampler(
            dataset=val_dataset,
            batch_sizes=config.classifier_guidance.dataset.val_batch_sizes,  # List of batch sizes for each bucket
            num_buckets=config.classifier_guidance.dataset.num_buckets,
            shuffle=False,
            seed=config.classifier_guidance.train.seed if hasattr(config.classifier_guidance.train, 'seed') else None,
            rank=0,
            num_replicas=1
        )
    else:
        dist_batch_sampler = DistributedBucketBatchSampler(
            dataset=val_dataset,
            batch_sizes=config.classifier_guidance.dataset.val_batch_sizes,  # List of batch sizes for each bucket
            num_buckets=config.classifier_guidance.dataset.num_buckets,
            shuffle=False,
            rank=0,
            num_replicas=1
        )
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_sampler=dist_batch_sampler,
        collate_fn=partial(collate_fn, pad_idx=val_dataset.pad_idx),
        prefetch_factor=config.classifier_guidance.dataset.prefetch_factor if config.classifier_guidance.dataset.num_workers > 0 else None,
        num_workers=config.classifier_guidance.dataset.num_workers,
        pin_memory=True,
        persistent_workers=True if config.classifier_guidance.dataset.num_workers > 0 else False,
        worker_init_fn=seed_worker
    )

    if config.classifier_guidance.as_regression:
        target_mean = torch.tensor(train_df['property'].mean(), device='cpu')
        target_std = torch.tensor(train_df['property'].std(), device='cpu')+jitter

        torch.save(target_mean, os.path.join(PROJECT_ROOT,
                                            'data', 
                                            'predictors', 
                                            config.classifier_guidance.property,
                                            str(config.classifier_guidance.dataset.dataset_name),
                                            'target_mean.pt'))
        torch.save(target_std, os.path.join(PROJECT_ROOT,
                                            'data', 
                                            'predictors', 
                                            config.classifier_guidance.property,
                                            str(config.classifier_guidance.dataset.dataset_name),
                                            'target_std.pt'))
    else:
        target_mean = None
        target_std = None

    return train_loader, val_loader, target_mean, target_std, ce_class_weights

def setup_wandb(config):
    ''' 
        setup wandb logging
    '''
    config_dict = OmegaConf.to_container(config, resolve=True)
    # TODO: figure out if it's better to upload the new config file? 
    # or use the one saved on wandb?

    # automatically handles resuming a run if needed
    return wandb.init(project=config.general.wandb.project,
                        entity=config.general.wandb.entity,
                        name=config.general.wandb.name,
                        mode=config.general.wandb.mode,
                        config=config_dict,
                        resume='must' if config.general.wandb.resume_run_id is not None else False,
                        id=config.general.wandb.resume_run_id
                    )

def load_data(config):
    train_df = pd.read_csv(os.path.join(PROJECT_ROOT,
                                        'data',
                                        'predictors',
                                        config.classifier_guidance.property,
                                        str(config.classifier_guidance.dataset.dataset_name),
                                        config.classifier_guidance.dataset.train_file))
    val_df = pd.read_csv(os.path.join(PROJECT_ROOT,
                                        'data',
                                        'predictors',
                                        config.classifier_guidance.property,
                                        str(config.classifier_guidance.dataset.dataset_name),
                                        config.classifier_guidance.dataset.val_file))
    print(f'Data sizes: train: {len(train_df)}, val: {len(val_df)}')
    return train_df, val_df

def construct_model(config, alphabet_size):
    if config.classifier_guidance.predictor_type=='neural_network':
        model = PropertyPredictor(config, alphabet_size)
    elif config.classifier_guidance.predictor_type=='encoderdecoder_classifier':
        model = EncoderDecoderClassifier(config, alphabet_size)
        if config.classifier_guidance.model.use_pretrained_weights:
            model = model.load_onmt_weights(
                config.classifier_guidance.onmt_checkpoint_path, 
                freeze_pretrained=config.classifier_guidance.model.freeze_pretrained
            )
    else:
        raise ValueError(f'Invalid predictor type: {config.classifier_guidance.predictor_type}')
    return model

def print_metrics(metrics, bin_range):
    output = f"\nCompletion {bin_range[0]}-{bin_range[1]}%: "

    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            output += f"{key} = {value.item():.4f}, "
        else:
            output += f"{key} = {value:.4f}, "

    print(output)

def nll_loss(pred_value, pred_log_var, target):
    """Negative log-likelihood loss with learned variance"""
    # Clamp log_var for numerical stability
    pred_log_var = torch.clamp(pred_log_var, min=-10, max=10)
    
    return 0.5 * pred_log_var + 0.5 * torch.exp(-pred_log_var) * (pred_value - target)**2
    

def stratified_evaluation_encoder_only_tanimoto_OLD(
    config, 
    epoch, 
    model, 
    dataloader, 
    run, 
    device,
    target_mean, 
    target_std, 
    pad_idx=1, 
    onmt_generator_wrapper=None,
    ce_class_weights=None
):
    bins = [(0, 20), (40, 60), (80, 100)]
    bin_results = {
        b: {
            'mse_loss': [], 'ranking_loss': [],
            'gap_mean': [], 'gap_min': [], 'gap_max': []
        } for b in bins
    }
    model.eval()
    with torch.no_grad():
        for batch_idx, (reactant_batch, product_batch, value_batch, full_length_batch, tgt_length_batch) in enumerate(dataloader):
            #assert all(c in classes for c in value_batch.squeeze().tolist()), f'value_batch: {value_batch.squeeze().tolist()} not in classes: {classes}'
            #print(f'evaluating with ranking loss: {config.classifier_guidance.eval.with_ranking_loss}')
            loss, main_loss, ranking_loss, correct_token_pred, value_batch_normalized, ranking_metrics = run_model_encoder_only(
                config=config,
                model=model,
                onmt_generator_wrapper=onmt_generator_wrapper,
                target_mean=target_mean,
                target_std=target_std,
                reactant_batch=reactant_batch,
                product_batch=product_batch,
                value_batch=value_batch,
                full_length_batch=full_length_batch,
                tgt_length_batch=tgt_length_batch,
                device=device,
                return_separate_losses=True,
                compute_average_loss=False,
                compute_ranking_loss=config.classifier_guidance.eval.with_ranking_loss,
                ce_class_weights=ce_class_weights
            )
            batch_size = reactant_batch.shape[0]
            # correctness: (batch_size*k,)
            correct_preds = torch.argmax(correct_token_pred, dim=-1)  # (batch,)
            correct = (correct_preds==value_batch_normalized.squeeze()).float()
            ranking_loss_per_batch = ranking_loss.reshape(batch_size, -1).mean(dim=-1)
            # Bin each (sample, position) pair
            for b_idx in range(batch_size):
                full_len = full_length_batch[b_idx].item()
                seq_len = tgt_length_batch[b_idx].item()
                completion_pct = seq_len / full_len * 100
                value = value_batch_normalized[b_idx].item()
                for b in bins:
                    if b[0] <= completion_pct < b[1]:
                        bin_results[b]['mse_loss'].append(main_loss[b_idx].detach().item())
                        bin_results[b]['ranking_loss'].append(ranking_loss_per_batch[b_idx].detach().item())
                        bin_results[b]['gap_mean'].append(ranking_metrics['gap_mean'][b_idx].detach().item())
                        bin_results[b]['gap_min'].append(ranking_metrics['gap_min'][b_idx].detach().item())
                        bin_results[b]['gap_max'].append(ranking_metrics['gap_max'][b_idx].detach().item())
                        break
    # Aggregate
    metrics = {}
    for b in bins:
        metrics[b] = {}
        n = len(bin_results[b]['mse_loss'])
        if n > 0:
            metrics[b] = {
                'mse_loss': sum(bin_results[b]['mse_loss']) / n,
                'ranking_loss': sum(bin_results[b]['ranking_loss']) / n,
                'gap_mean': sum(bin_results[b]['gap_mean']) / n,
                'gap_min': sum(bin_results[b]['gap_min']) / n,
                'gap_max': sum(bin_results[b]['gap_max']) / n,
                'count': n,
            }
        else:
            metrics[b] = {
            }
    return metrics

def stratified_evaluation_encoder_only_OLD(
    config, 
    epoch, 
    model, 
    dataloader, 
    run, 
    device,
    target_mean, 
    target_std, 
    pad_idx=1, 
    onmt_generator_wrapper=None,
    ce_class_weights=None
):
    #bins = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
    bins = [(0, 20), (40, 60), (80, 100)]
    classes = [int(c) for c in config.classifier_guidance.train.val_classes.split('c')]
    bin_results = {
        #b: {'loss': [], 'ce_loss': [], 'ranking_loss': [], 'correct': [], 'class_confidence': []} for b in bins
        c: {
            b: {
                'ce_loss': [], 'ranking_loss': [], 'correct': [], 'class_confidence': [],
                'gap_mean': [], 'gap_min': [], 'gap_max': [], 'clf_logit_range': [], 'clf_logit_std': []
            } for b in bins
        } for c in classes
    }
    model.eval()
    with torch.no_grad():
        for batch_idx, (reactant_batch, product_batch, value_batch, full_length_batch, tgt_length_batch) in enumerate(dataloader):
            #assert all(c in classes for c in value_batch.squeeze().tolist()), f'value_batch: {value_batch.squeeze().tolist()} not in classes: {classes}'
            #print(f'evaluating with ranking loss: {config.classifier_guidance.eval.with_ranking_loss}')
            loss, ce_loss, ranking_loss, correct_token_pred, value_batch_normalized, ranking_metrics = run_model_encoder_only(
                config=config,
                model=model,
                onmt_generator_wrapper=onmt_generator_wrapper,
                target_mean=target_mean,
                target_std=target_std,
                reactant_batch=reactant_batch,
                product_batch=product_batch,
                value_batch=value_batch,
                full_length_batch=full_length_batch,
                tgt_length_batch=tgt_length_batch,
                device=device,
                return_separate_losses=True,
                compute_average_loss=False,
                compute_ranking_loss=config.classifier_guidance.eval.with_ranking_loss,
                ce_class_weights=ce_class_weights
            )
            batch_size = reactant_batch.shape[0]
            # correctness: (batch_size*k,)
            correct_preds = torch.argmax(correct_token_pred, dim=-1)  # (batch,)
            prob_of_correct_class = torch.softmax(correct_token_pred, dim=-1)[
                torch.arange(batch_size), 
                value_batch_normalized.squeeze().long()
            ]
            correct = (correct_preds==value_batch_normalized.squeeze()).float()
            ranking_loss_per_batch = ranking_loss.reshape(batch_size, -1).mean(dim=-1)
            # Bin each (sample, position) pair
            for b_idx in range(batch_size):
                full_len = full_length_batch[b_idx].item()
                seq_len = tgt_length_batch[b_idx].item()
                completion_pct = seq_len / full_len * 100
                value = value_batch_normalized[b_idx].item()
                for c in classes:
                    if c == value:
                        for b in bins:
                            if b[0] <= completion_pct < b[1]:
                                bin_results[c][b]['ce_loss'].append(ce_loss[b_idx].detach().item())
                                bin_results[c][b]['ranking_loss'].append(ranking_loss_per_batch[b_idx].detach().item())
                                bin_results[c][b]['correct'].append(correct[b_idx].detach().item())
                                bin_results[c][b]['class_confidence'].append(prob_of_correct_class[b_idx].detach().item())
                                bin_results[c][b]['gap_mean'].append(ranking_metrics['gap_mean'][b_idx].detach().item())
                                bin_results[c][b]['gap_min'].append(ranking_metrics['gap_min'][b_idx].detach().item())
                                bin_results[c][b]['gap_max'].append(ranking_metrics['gap_max'][b_idx].detach().item())
                                bin_results[c][b]['clf_logit_range'].append(ranking_metrics['clf_logit_range'][b_idx].detach().item())
                                bin_results[c][b]['clf_logit_std'].append(ranking_metrics['clf_logit_std'][b_idx].detach().item())
                                break
                        break
                # for bin_range in bins:
                #     if bin_range[0] <= completion_pct < bin_range[1]:
                #         bin_results[bin_range]['loss'].append(loss[b_idx].detach().item())
                #         bin_results[bin_range]['correct'].append(correct[b_idx].detach().item())
                #         bin_results[bin_range]['ce_loss'].append(ce_loss[b_idx].detach().item())
                #         bin_results[bin_range]['ranking_loss'].append(ranking_loss_per_batch[b_idx].detach().item())
                #         bin_results[bin_range]['class_confidence'].append(prob_of_correct_class[b_idx].detach().item())
                #         break
    # Aggregate
    metrics = {}
    for b in bins:
        metrics[b] = {}
        for c in classes:
            n = len(bin_results[c][b]['ce_loss'])
            if n > 0:
                metrics[b][c] = {
                    'ce_loss': sum(bin_results[c][b]['ce_loss']) / n,
                    'ranking_loss': sum(bin_results[c][b]['ranking_loss']) / n,
                    'accuracy': sum(bin_results[c][b]['correct']) / n,
                    'class_confidence': sum(bin_results[c][b]['class_confidence']) / n,
                    'gap_mean': sum(bin_results[c][b]['gap_mean']) / n,
                    'gap_min': sum(bin_results[c][b]['gap_min']) / n,
                    'gap_max': sum(bin_results[c][b]['gap_max']) / n,
                    'clf_logit_range': sum(bin_results[c][b]['clf_logit_range']) / n,
                    'clf_logit_std': sum(bin_results[c][b]['clf_logit_std']) / n,
                    'count': n,
                }
            else:
                metrics[b][c] = {
                    # 'ce_loss': float('nan'), 
                    # 'ranking_loss': float('nan'), 
                    # 'accuracy': float('nan'), 
                    # 'class_confidence': float('nan'),
                    # 'gap_mean': float('nan'),
                    # 'gap_min': float('nan'),
                    # 'gap_max': float('nan'),
                    # 'clf_logit_range': float('nan'),
                    # 'clf_logit_std': float('nan'),
                }
    return metrics

def stratified_evaluation_encoderdecoder_classifier(config, epoch, model, dataloader, run, device, target_mean, target_std, pad_idx=1):
    bins = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
    bin_results = {b: {'loss': [], 'correct': []} for b in bins}
    
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            tgt_seqs, product_batch, true_values, _, _ = batch
            tgt_seqs = tgt_seqs.to(device)
            product_batch = product_batch.to(device)
            true_values = true_values.to(device)  # (batch_size,) or (batch_size, 1)
            # Get predictions at all positions: (batch, seq_len, num_classes)
            logits = model(product=product_batch, reactants=tgt_seqs, return_all_positions=True)
            batch_size, seq_len, num_classes = logits.shape
            # Expand targets to match: (batch, seq_len)
            targets = true_values.long().squeeze(-1)  # (batch_size,)
            if targets.dim() == 1:
                targets_expanded = targets.unsqueeze(1).expand(-1, seq_len)  # (batch, seq_len)
            else:
                targets_expanded = targets
            # Compute per-position loss: (batch, seq_len)
            logits_flat = logits.reshape(-1, num_classes)  # (batch*seq_len, num_classes)
            targets_flat = targets_expanded.reshape(-1)     # (batch*seq_len,)
            loss = F.cross_entropy(logits_flat, targets_flat, reduction='none').reshape(batch_size, seq_len)
            # Per-position correctness: (batch, seq_len)
            preds = torch.argmax(logits, dim=-1)  # (batch, seq_len)
            correct = (preds == targets_expanded).float()
            # Get actual sequence lengths (excluding padding)
            # Assuming padding token is pad_idx; adjust if different
            seq_lengths = (tgt_seqs != pad_idx).sum(dim=-1)  # (batch_size,)
            # Bin each (sample, position) pair
            for b_idx in range(batch_size):
                full_len = seq_lengths[b_idx].item()
                for pos in range(int(full_len)):  # only non-padded positions
                    completion_pct = (pos + 1) / full_len * 100
                    for bin_range in bins:
                        if bin_range[0] <= completion_pct < bin_range[1]:
                            bin_results[bin_range]['loss'].append(loss[b_idx, pos].item())
                            bin_results[bin_range]['correct'].append(correct[b_idx, pos].item())
                            break
    # Aggregate
    metrics = {}
    for b in bins:
        n = len(bin_results[b]['loss'])
        if n > 0:
            metrics[b] = {
                'loss': sum(bin_results[b]['loss']) / n,
                'accuracy': sum(bin_results[b]['correct']) / n,
                'count': n,
            }
        else:
            metrics[b] = {'loss': float('nan'), 'accuracy': float('nan'), 'count': 0}
    
    return metrics

def stratified_evaluation_old(config, epoch, model, dataloader, run, device, target_mean, target_std):
    """Evaluate model across different completion percentage bins using batched data.
    
    Args:
        model: PyTorch model with a predict or forward method
        dataloader: DataLoader providing batches of (partial_seqs, true_values, full_seqs)
    """
    # Define bins as percentage ranges
    bins = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
    bin_results = {bin_range: {'pred_values': [],
                               'log_var': [],
                               'true_values': [],
                               'error': [], 
                               'variance': [],
                               'full_length': [],
                               'loss': [],
                               'picp': [],
                               'miw': [],
                               'accuracy': [],
                               'confidence': [],
                               'bin_count': []} for bin_range in bins}
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            if config.classifier_guidance.predictor_type=='neural_network':
                partial_seqs, true_values, full_length_batch, src_length_batch = batch
                product_batch = torch.zeros_like(partial_seqs) # not used
            elif config.classifier_guidance.predictor_type=='encoderdecoder_classifier':
                partial_seqs, product_batch, true_values, full_length_batch, src_length_batch = batch
            # Move to device if using GPU
            partial_seqs = partial_seqs.to(device)
            product_batch = product_batch.to(device)
            true_values = true_values.to(device)
            if config.classifier_guidance.as_regression:
                true_values_normalized = (true_values - target_mean.to(device)) / target_std.to(device)
            else:
                true_values_normalized = true_values
            # Get predictions
            if config.classifier_guidance.predictor_type=='neural_network':
                pred_normalized = model(partial_seqs)
            elif config.classifier_guidance.predictor_type=='encoderdecoder_classifier':
                pred_normalized = model(partial_seqs, product_batch, return_all_positions=True)
            loss = compute_loss(config, pred_normalized, src_length_batch,
                                full_length_batch, true_values_normalized, device)
            if config.classifier_guidance.as_regression:
                if config.classifier_guidance.train.loss=='nll':
                    pred_values_normalized, log_var_normalized = pred_normalized
                else:
                    pred_values_normalized = pred_normalized
                    log_var_normalized = None
                pred_values = pred_values_normalized * target_std.to(device) + target_mean.to(device)
                log_var = log_var_normalized + 2 * torch.log(target_std.to(device)) if log_var_normalized is not None else None
            else:
                pred_values = pred_normalized
            # Get completion percentages for the batch
            print(f'src_length_batch: {src_length_batch}')
            print(f'full_length_batch: {full_length_batch}')
            completion_pcts = (src_length_batch / full_length_batch.squeeze(1) * 100).tolist()
            print(f'completion_pcts: {completion_pcts}')
            # Process each sample in the batch
            for i, completion_pct in enumerate(completion_pcts):
                for bin_range in bins:
                    if bin_range[0] <= completion_pct < bin_range[1]:
                        # Calculate error
                        if config.classifier_guidance.as_regression:
                            error = (pred_values[i] - true_values[i])**2
                            variance = (true_values[i] - torch.mean(true_values))**2
                            bin_results[bin_range]['error'].append(error)
                            bin_results[bin_range]['variance'].append(variance)
                            bin_results[bin_range]['loss'].append(loss)
                            if config.classifier_guidance.train.loss=='nll':
                                picp = compute_picp(pred_values[i], log_var[i], true_values[i])
                                bin_results[bin_range]['picp'].append(picp)
                                miw = compute_miw(log_var[i])
                                bin_results[bin_range]['miw'].append(miw)
                                bin_results[bin_range]['pred_values'].append(pred_values[i])
                                bin_results[bin_range]['log_var'].append(torch.exp(log_var[i]))
                                bin_results[bin_range]['true_values'].append(true_values[i])
                                bin_results[bin_range]['full_length'].append(full_length_batch[i])
                            # accuracy, confidence, bin_count = expected_calibration_error(error, variance, num_bins=10, threshold=0.1)
                            # bin_results[bin_range]['accuracy'].append(accuracy)
                            # bin_results[bin_range]['confidence'].append(confidence)
                            # bin_results[bin_range]['bin_count'].append(bin_count)
                        else:
                            # compute accuracy
                            accuracy = (pred_values[i] == true_values[i]).float()
                            bin_results[bin_range]['accuracy'].append(accuracy)
    # Calculate metrics per bin
    metrics = {}
    for bin_range in bin_results.keys():
        if config.classifier_guidance.as_regression:
            errors = bin_results[bin_range]['error']
            variances = bin_results[bin_range]['variance']
            if errors:
                # ece = calculate_ece(bin_results[bin_range]['accuracy'],
                #                     bin_results[bin_range]['confidence'],
                #                     bin_results[bin_range]['bin_count'])
                # (config, predictions, variances, targets, num_bins=10)
                if config.classifier_guidance.train.loss=='nll':
                    calibration_error = uncertainty_calibration_plot(config=config,
                                                                    predictions=bin_results[bin_range]['pred_values'],
                                                                    variances=bin_results[bin_range]['log_var'],
                                                                    errors=bin_results[bin_range]['error'],
                                                                    targets=bin_results[bin_range]['true_values'],
                                                                    plot_name=f'calibration_plot_epoch_{epoch}_{bin_range[0]}-{bin_range[1]}%',
                                                                    wandb_panel=f'validation-{bin_range[0]}-{bin_range[1]}%',
                                                                    run=run,
                                                                    num_bins=min(len(bin_results[bin_range]['pred_values']), 10))
                    uncertainty_length_corr, error_length_corr = analyze_uncertainty_by_length(config=config,
                                                                                                errors=bin_results[bin_range]['error'],
                                                                                                variances=bin_results[bin_range]['log_var'],
                                                                                                lengths=bin_results[bin_range]['full_length'],
                                                                                                plot_name=f'uncertainty_length_corr_epoch_{epoch}_{bin_range[0]}-{bin_range[1]}%',
                                                                                                wandb_panel=f'validation-{bin_range[0]}-{bin_range[1]}%',
                                                                                                run=run)
                metrics[bin_range] = {
                    'mse': sum(errors) / len(errors),
                    'rmse': torch.sqrt(sum(errors) / len(errors)),
                    'r_squared': 1 - (sum(errors) / sum(variances)),
                    'loss': sum(bin_results[bin_range]['loss']) / len(bin_results[bin_range]['loss']),
                    'count': len(errors),
                }
                if config.classifier_guidance.train.loss=='nll':
                    metrics[bin_range]['picp'] = sum(bin_results[bin_range]['picp']) / len(bin_results[bin_range]['picp'])
                    metrics[bin_range]['miw'] = sum(bin_results[bin_range]['miw']) / len(bin_results[bin_range]['miw'])
                    metrics[bin_range]['calibration_error'] = calibration_error
                    metrics[bin_range]['uncertainty_length_corr'] = uncertainty_length_corr
                    metrics[bin_range]['error_length_corr'] = error_length_corr
                    # add ece here
                print_metrics(metrics[bin_range], bin_range)
            else:
                metrics[bin_range] = {'mse': None, 'rmse': None, 'r_squared': None, 'loss': None, 'picp': None, 'miw': None, 'count': 0}
                print(f"No samples in {bin_range[0]}-{bin_range[1]}% bin")
        else:
            metrics[bin_range] = {
                'accuracy': sum(bin_results[bin_range]['accuracy']) / len(bin_results[bin_range]['accuracy']) if len(bin_results[bin_range]['accuracy']) > 0 else 0,
                'count': len(bin_results[bin_range]['accuracy']),
            }

    return metrics

def regular_evaluation(model, val_loader, target_mean, target_std, scheduler=None, epoch=None, device=None):
    model.eval()
    total_val_loss = 0
    total_variance = 0
    total_sse = 0
    for seq_batch, value_batch, full_length_batch, src_length_batch in val_loader:
        seq_batch = seq_batch.to(device)
        value_batch = value_batch.to(device)
        value_batch_normalized = (value_batch - target_mean.to(device)) / target_std.to(device)
        pred = model(seq_batch)
        weights = (src_length_batch.unsqueeze(1) / full_length_batch).to(device)
        val_loss = F.mse_loss(pred, value_batch_normalized, reduction='none') * weights
        val_loss = val_loss.sum()
        total_val_loss += val_loss.item()
        # Denormalize predictions for metric calculation
        pred_unnormalized = pred * target_std.to(device) + target_mean.to(device)
        # Calculate metrics on the original scale
        sse = torch.sum((pred_unnormalized - value_batch) ** 2).item()
        total_sse += sse
        # Calculate variance on original scale
        variance = torch.sum((value_batch - torch.mean(value_batch)) ** 2).item()
        total_variance += variance

    val_avg = total_val_loss / len(val_loader)
    if scheduler is not None:
        scheduler.step(val_avg)
    rmse = math.sqrt(total_sse / len(val_loader.dataset))
    r_squared = 1 - (total_sse / total_variance) if total_variance != 0 else 0
    print(f'======= Val Loss: {val_avg}, RMSE: {rmse}, R-squared: {r_squared} for epoch {epoch} =======')
    return val_avg, rmse, r_squared


def setup_translator(classifier_config: dict):
    # Load your config file
    config_path = os.path.join(PROJECT_ROOT, 
                               "configs", 
                               "toy_experiment_onmt",
                                "translate.yml")
    with open(config_path, "r") as f:
        translator_config = yaml.safe_load(f)
    # Create opt namespace
    opt = argparse.Namespace()
    for key, value in translator_config.items():
        setattr(opt, key, value)
   # model_dir = os.path.join(PROJECT_ROOT, "checkpoints", "toy_experiment", classifier_config.classifier_guidance.experiment_name)
    opt.models = [classifier_config.classifier_guidance.onmt_checkpoint_path]
    # Set device correctly
    opt.gpu = -1 if not torch.cuda.is_available() else 0
    opt.output = os.path.join(PROJECT_ROOT, 
                              "experiments", 
                              "toy_experiment",
                              classifier_config.classifier_guidance.experiment_name, 
                              "translations.txt")
    # Validate options
    ArgumentParser.validate_translate_opts(opt)
    # Build translator
    if classifier_config.classifier_guidance.guidance_scale > 0:
        print(f'Using classifier guidance. Guidance scale: {classifier_config.classifier_guidance.guidance_scale}')
        translator = build_classifier_guided_translator(opt, 
                                                        report_score=False,
                                                        logger=None,
                                                        out_file=None,
                                                        config=classifier_config)
    elif classifier_config.classifier_guidance.guidance_scale == 0:
        print(f'Not using classifier guidance. Guidance scale: {classifier_config.classifier_guidance.guidance_scale}')
        translator = build_translator(opt, report_score=False)
    else:
        raise ValueError(f'Invalid guidance scale: {classifier_config.classifier_guidance.guidance_scale}')

    return translator, opt

def translate(src_lines, translator, opt):
    '''
    run translator on raw_src and raw_tgt.

        raw_src: list of strings
        raw_tgt: list of strings
        translator: translator object
    '''
    # Whole sequence as one input (matching training format)
    source_lines = [s.strip().split(' ') for s in src_lines]
    # TODO: replace with a perfect classifier
    all_scores, all_predictions = translator.translate(
        src=source_lines,
        src_feats=defaultdict(list),
        tgt=None,
        batch_size=opt.batch_size,
        batch_type='sents',
        attn_debug=opt.attn_debug,
        align_debug=opt.align_debug,
    )

    return source_lines, all_predictions, all_scores

def train_classifier(src_file: str, 
                     lengths_file: str, 
                     onmt_checkpoint_path: str,
                     config: dict):
    # generate classifier data
    vocab = get_vocab_from_trained_model(onmt_checkpoint_path)
    checkpoint_dir = os.path.join(PROJECT_ROOT, 
                                  "experiments",
                                   "toy_experiment",
                                    config.classifier_guidance.experiment_name,
                                    "classifier")
    os.makedirs(checkpoint_dir, exist_ok=True)

    data_classifier = classifier_data_to_int(src_file, lengths_file, onmt_checkpoint_path)
    ###### comparing this vocab with the onmt vocab
    print(f'Vocab from classifier: {vocab}')
    # get onmt vocab from checkpoint
    #checkpoint_path = '/scratch/project_2006950/multiguide/checkpoints/toy_experiment/onmt_train_vec_size_256_time_stamp_20250721_170848/onmt_model_step_6000.pt'
    vocab_onmt = get_vocab_from_trained_model(onmt_checkpoint_path)
    print(f'Vocab from onmt: {vocab_onmt}')
    model = PropertyPredictor(config=config, alphabet_size=len(vocab))
    model = model.to(device)
    print(f'===== Training on device {device}, with vocab size {len(vocab)}')
    optimizer = torch.optim.Adam(model.parameters(), lr=config.classifier_guidance.train.learning_rate)
    dataloader = DataLoader(data_classifier, batch_size=config.classifier_guidance.train.batch_size, shuffle=True)

    loss_fn = nn.CrossEntropyLoss()
    # TODO: maybe normalize the data before regression??
    for epoch in range(config.classifier_guidance.train.num_epochs):
        total_loss = 0
        for batch_idx, batch in enumerate(dataloader):
            optimizer.zero_grad() 
            x, y, src_length, full_length = batch
            # if src_length.item() < 4:
            #     continue
            x = x.to(device).long()
            y = y.to(device).float()
            y_pred = model(x)
            weight = (src_length.unsqueeze(1)/full_length).to(device)
            y_classes = (y == 7.).long() 
            loss = loss_fn(y_pred, y_classes) * weight
            loss = loss.sum()/weight.sum()
            loss.backward()
            total_loss += loss.item()
        if epoch%config.classifier_guidance.train.print_every==0: 
            print(f'epoch {epoch} total loss: {total_loss}')
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                # 'target_mean': torch.zeros(1),
                # 'target_std': torch.ones(1),
                'target_mean': torch.mean(torch.tensor([d[1] for d in data_classifier]).float()),
                'target_std': torch.std(torch.tensor([d[1] for d in data_classifier]).float()),
                'epoch': epoch,
                'loss': loss.item()
            }, os.path.join(checkpoint_dir, f"classifier_{epoch}.pt"))
        optimizer.step()
    
    # save checkpoint and optimizer state
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        # 'target_mean': torch.zeros(1),
        # 'target_std': torch.ones(1),
        'target_mean': torch.mean(torch.tensor([d[1] for d in data_classifier]).float()),
        'target_std': torch.std(torch.tensor([d[1] for d in data_classifier]).float()),
        'epoch': epoch,
        'loss': loss.item()
    }, os.path.join(checkpoint_dir, f"classifier_{epoch}.pt"))

def evaluate_translations(source_lines: List[str], 
                          all_predictions: List[List[str]],
                          all_scores: List[List[float]],
                          config: dict):
    accuracy = 0
    longest_accuracy = 0
    shortest_accuracy = 0
    for src, preds, scores in zip(source_lines, all_predictions, all_scores):
        # len(preds) = beam_size
        # for now we only consider the first prediction, check that it's correct
        # and print the score
        src_string = " ".join(src)
        simplifications = simplify_expression(src_string, degree=2)
        if config.classifier_guidance.guidance_scale > 0.:
            if preds[0] in simplifications:
                accuracy += 1
            if preds[0] == simplifications[0]:
                longest_accuracy += 1
                print(f'correct, src: {src_string.strip()}, pred: {preds[0]} with score {torch.exp(scores[0])}')
            elif preds[0] == simplifications[1]:
                shortest_accuracy += 1
                print(f'correct, src: {src_string.strip()}, pred: {preds[0]} with score {torch.exp(scores[0])}')
            else:
                correct = simplifications[not int(config.classifier_guidance.target_class_index)]
                print(f'incorrect, src: {src_string.strip()}, correct: {correct}, pred: {preds[0]} with score {torch.exp(scores[0])}')
        elif config.classifier_guidance.guidance_scale == 0.:
            if preds[0] == simplifications[0]: # first one is longest
                accuracy += 1
                longest_accuracy += 1
                print(f'correct, src: {src_string.strip()}, pred: {preds[0]} with score {torch.exp(scores[0])}')
            elif preds[0] == simplifications[1]: # second one is shortest
                shortest_accuracy += 1
                accuracy += 1
                print(f'correct, src: {src_string.strip()}, pred: {preds[0]} with score {torch.exp(scores[0])}')
            else:
                print(f'incorrect, src: {src_string.strip()}, correct: {simplifications[0]}, pred: {preds[0]} with score {torch.exp(scores[0])}')
    print(f'results for {config.classifier_guidance.target_class_index} with guidance scale {config.classifier_guidance.guidance_scale}')
    print(f'Accuracy: {accuracy/len(source_lines)}')
    print(f'Longest accuracy: {longest_accuracy/len(source_lines)}')
    print(f'Shortest accuracy: {shortest_accuracy/len(source_lines)}')
    # log to wandb
    # start wandb run
    if config.general.wandb.mode=='online':
        config_dict = OmegaConf.to_container(config, resolve=True)
        run = wandb.init(project=config.general.wandb.project,
                        entity=config.general.wandb.entity,
                        name=config.general.wandb.name,
                        mode=config.general.wandb.mode,
                        config=config_dict,
                        resume='must' if config.general.wandb.resume_run_id is not None else False,
                        id=config.general.wandb.resume_run_id
                    )
        run.log({
            'accuracy': accuracy/len(source_lines),
            'longest_accuracy': longest_accuracy/len(source_lines),
            'shortest_accuracy': shortest_accuracy/len(source_lines),
        }, step=run.step)

