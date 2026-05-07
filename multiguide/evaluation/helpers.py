'''
This file contains helper functions for the multiguide package.
'''
import os
import time
import json
import pickle
import json
import re
import random
from itertools import combinations
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union, Any, Optional
import sys
from unittest.mock import MagicMock
# Mock the problematic RDKit drawing modules
sys.modules['rdkit.Chem.Draw.rdMolDraw2D'] = MagicMock()
sys.modules['rdkit.Chem.Draw'] = MagicMock()

from rdkit import Chem
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml
import argparse
import onmt
# Force pytorch_lightning.utilities.memory to fully initialize before importing
# chemformer — chemformer's pre_train.py monkey-patches
# pl.utilities.memory.get_gpu_memory_map at import time, which fails with a
# circular import error if pl.utilities hasn't been eagerly loaded yet.
import pytorch_lightning  # noqa: F401
import pytorch_lightning.utilities  # noqa: F401
import pytorch_lightning.utilities.memory  # noqa: F401
from chemformer.molbart.models.pre_train import PreNormEncoderLayer

_original_forward = PreNormEncoderLayer.forward

def _patched_forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=None):
    return _original_forward(self, src, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask)

PreNormEncoderLayer.forward = _patched_forward
from multiguide.onmt.guided_translator import TranslatorClassifierGuided
from syntheseus.reaction_prediction.utils.inference import (
    get_unique_file_in_dir,
)
from rxn_insight.reaction import Reaction

from syntheseus import Molecule
from syntheseus.search.analysis.route_extraction import (
    iter_routes_time_order,
)
from chemformer.molbart.models.pre_train import PreNormEncoderLayer, PreNormDecoderLayer

# Patch encoder
_original_encoder_forward = PreNormEncoderLayer.forward

def _patched_encoder_forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=None):
    return _original_encoder_forward(self, src, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask)

PreNormEncoderLayer.forward = _patched_encoder_forward

# Patch decoder
_original_decoder_forward = PreNormDecoderLayer.forward

def _patched_decoder_forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                              tgt_key_padding_mask=None, memory_key_padding_mask=None,
                              tgt_is_causal=None, memory_is_causal=None):
    return _original_decoder_forward(
        self, tgt, memory,
        tgt_mask=tgt_mask,
        memory_mask=memory_mask,
        tgt_key_padding_mask=tgt_key_padding_mask,
        memory_key_padding_mask=memory_key_padding_mask
    )

PreNormDecoderLayer.forward = _patched_decoder_forward

from syntheseus.reaction_prediction.inference import RootAlignedModel, RetroKNNModel, Graph2EditsModel, MEGANModel, LocalRetroModel
from syntheseus.reaction_prediction.inference import MHNreactModel, GLNModel, ChemformerModel
from multiguide.syntheseus.single_step_models.neural_sym import NeuralSymPredictor
from multiguide.helpers import PROJECT_ROOT
from multiguide.dataset.helpers import turn_seq_to_ids, turn_results_to_mol_smiles, get_similarity, \
                                        compare_reactant_smiles, class_to_idx, get_tanimoto, get_vocab_from_trained_model
from multiguide.dataset.helpers import augment_with_rootaligned_data, smi_tokenizer
from multiguide.property.property_predictor import PropertyPredictor
from multiguide.syntheseus.single_step_models.root_aligned_forward import RootAlignedForwardModel
from syntheseus.search.analysis import diversity
from multiguide.dataset.helpers import remove_dative_bonds, class_to_idx, get_tanimoto, remove_dative_bonds_one_molecule

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_translator_model(model_dir=None):
    if model_dir is None:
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
    opt.gpu = -1 if str(device) == "cpu" else 0 # index of first gpu
    print(f'========= opt.gpu: {opt.gpu}')
    setattr(opt, "synthon", False)
    load_test_model = (
        onmt.decoders.ensemble.load_test_model
        if len(opt.models) > 1
        else onmt.model_builder.load_test_model
    )
    fields, model, model_opt = load_test_model(opt)
    scorer = onmt.translate.GNMTGlobalScorer.from_opt(opt)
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
    return translator

def get_rows_per_batch(reaction_batch, results):
    '''
        This function gets the rows per batch.
    '''
    rows_per_batch = []
    for product_idx, product_results in enumerate(results):
        for sample_idx, sample_result in enumerate(product_results):
            row = {
                'product_smi': reaction_batch[product_idx].product,
                'true_reactants': reaction_batch[product_idx].reactants,
                'ground_truth_class': reaction_batch[product_idx].ground_truth_class,
                'target_class': reaction_batch[product_idx].target_class,
                'true_most_similar_reactants_similarity': reaction_batch[product_idx].most_similar_reactants_similarity,
                'true_least_similar_reactants_similarity': reaction_batch[product_idx].least_similar_reactants_similarity,
                'true_most_similar_reactants': reaction_batch[product_idx].most_similar_reactants,
                'true_least_similar_reactants': reaction_batch[product_idx].least_similar_reactants,
                'true_similarity_to_target': reaction_batch[product_idx].similarity_to_target, # NOTE: only available in routes data
                'conditional_starting_material': reaction_batch[product_idx].conditional_starting_material,
                'conditional_target': reaction_batch[product_idx].conditional_target,
                'original_target': reaction_batch[product_idx].original_target,
                'original_starting_material': reaction_batch[product_idx].original_starting_material,
                'route_most_starting_material': reaction_batch[product_idx].route_starting_material,
                'immediate_most_starting_material': reaction_batch[product_idx].immediate_starting_material,
                'reactant_predictions': sample_result,
                'product_idx': product_idx,
                'sample_index': sample_idx
            }
            rows_per_batch.append(row)
    return rows_per_batch

def save_df(df, config, out_file_name):
    '''
        This function saves the dataframe.
    '''
    out_dir = os.path.join(
        PROJECT_ROOT,
        'experiments', 
        config.general.experiment_group,
        config.general.experiment_params,
        config.general.experiment_name
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(
        out_dir,
        out_file_name
    )
    df.to_csv(out_path, index=False)
    return out_path

def preprocess_results_df(
    df: pd.DataFrame, classifier_checkpoint=None, true_routes=None
) -> pd.DataFrame:
    """
    Preprocess a results DataFrame by adding derived columns.
    
    Args:
        df: Results DataFrame
        classifier_checkpoint: Optional checkpoint for denormalizing classifier outputs
    
    Returns:
        Preprocessed DataFrame
    """
    df = df.copy()
    if 'rxn_insight_info' in df.columns:
        df['rxn_insight_NAME'] = df['rxn_insight_info'].apply(lambda x: eval(x)['NAME'] if pd.notna(x) and x is not None else None)

    # Parse evaluation columns
    if 'round_trip_accuracy' in df.columns:
        df['round_trip_accuracy'] = df[['round_trip_results', 'product_smi']].apply(
            lambda x: x['product_smi'] in eval(x['round_trip_results']),
            axis=1
        )
    # Add exact match column (you'll need to implement compare_reactant_smiles)
    if 'reactant_predictions' in df.columns and 'true_reactants' in df.columns:
        # Placeholder - replace with your actual comparison function
        df['topk'] = df.apply(
            lambda row: compare_reactant_smiles(row['reactant_predictions'], row['true_reactants']), 
            axis=1
        )
    # Combined correctness metric
    if 'topk' in df.columns and 'round_trip_accuracy' in df.columns:
        df['is_round_trip_correct'] = df['topk'] | df['round_trip_accuracy']
    # compute tanimoto to starting material
    # TODO: this should move to evaluation script
    if 'conditional_starting_material' in df.columns:
        if df['conditional_starting_material'].notna().any():
            # remove both possible separators . and <unk>, then remove end token </s>
            df['conditional_starting_material_smi'] = df['conditional_starting_material'].apply(lambda x: x.split('<unk>')[-1].split('.')[-1].split('</s>')[0])
            df['pred_tanimoto_to_starting_material'] = df.apply(lambda x: get_tanimoto(x['conditional_starting_material_smi'], x['reactant_predictions']), axis=1)
            df['true_tanimoto_to_starting_material'] = df.apply(lambda x: get_tanimoto(x['conditional_starting_material_smi'], x['true_reactants']), axis=1)
    # compute true class
    # TODO: this should move to evaluation script
    if df['target_class'].isna().any():
        # recompute true class
        df['target_class'] = df.apply(lambda x: get_rxn_insight_info([x['true_reactants'] + '>>' + x['product_smi']]), axis=1)
    return df
    
def augment_with_rootalignment(df, augmentation=20):
    if augmentation==0:
        return df[['sorted_cano_reactants', 'sorted_cano_products', 'reaction_type']].rename(columns={
            'sorted_cano_reactants': 'reactant', 
            'sorted_cano_products': 'product', 
            'reaction_type': 'property'
        })
    aug_reactants = []
    aug_products = []
    aug_reaction_type = []
    for i in range(df.shape[0]):
        if i % 1000 == 0:
            print(f'Processing {i} / {df.shape[0]}')
        results = augment_with_rootaligned_data(
            product=df['reactants>reagents>production'].iloc[i].split('>>')[-1], 
            reactant=df['reactants>reagents>production'].iloc[i].split('>>')[0], 
            augmentation=augmentation, 
            root_aligned=True
        )
        aug_products.extend(results['src_data'])
        aug_reactants.extend(results['tgt_data'])
        aug_reaction_type.extend([df['reaction_type'].iloc[i]] * augmentation)

    aug_df = pd.DataFrame({'reactant': aug_reactants, 'product': aug_products, 'property': aug_reaction_type})
    return aug_df

def corrupt_one_reactant(reactant, vocab, noise_ratio=0.1):
    indices_to_replace = random.sample(range(len(reactant)), int(len(reactant)*noise_ratio))
    print(f'original reactant: {reactant}, with noise ratio {noise_ratio}')
    for i in indices_to_replace:
        new_token = random.choice(vocab)
        print(f'replacing {reactant[i]} @ {i} with {new_token}')
        reactant = reactant[:i] + new_token + reactant[i+1:]
        print(f'new reactant: {reactant}')
    return reactant
    
def corrupt_one_reactant_at_one_pos(reactant, vocab, original_class, wrong_class): 
    # Corrupt the sequence
    reactant_tokens = smi_tokenizer(reactant)[0].split(' ')
    seq_len = len(reactant_tokens)
    corrupt_pos = random.randint(1, seq_len - 1)
    original_token = reactant_tokens[corrupt_pos]
    candidates = [t for t in vocab if t != original_token]
    new_token = random.choice(candidates)
    corrupted_tokens = reactant_tokens[:corrupt_pos] + [new_token] + reactant_tokens[corrupt_pos + 1:]
    corrupted = ''.join(corrupted_tokens)
    
    # Create the label tensor directly
    labels = torch.full((seq_len,), original_class, dtype=torch.long)
    labels[corrupt_pos:] = wrong_class
    
    return corrupted, labels.tolist()

def augment_with_wrong_tokens(df, vocab, perc_reactants_to_augment=0.1, wrong_class=11):
    if perc_reactants_to_augment==0:
        print(f'===== No wrong token augmentations from df (perc_reactants_to_augment={perc_reactants_to_augment}), returning original df.')
        return df
    assert isinstance(df['property'].iloc[0], list), 'property must be a list when augmenting with wrong tokens.'
    sample_df = df.sample(frac=perc_reactants_to_augment)
    results = sample_df.apply(
        lambda x: corrupt_one_reactant_at_one_pos(
            reactant=x['reactant'],
            vocab=vocab,
            original_class=x['property'][0] if isinstance(x['property'], list) else x['property'],
            wrong_class=wrong_class
        ),
        axis=1
    )
    wrong_reactants = results.apply(lambda x: x[0])
    wrong_labels = results.apply(lambda x: x[1])
    wrong_df = pd.DataFrame({'reactant': wrong_reactants, 'product': sample_df['product'], 'property': wrong_labels})
    aug_df = pd.concat([df, wrong_df])
    return aug_df

def get_property_tensor(row): 
    reaction_tensor = torch.full((row['full_length'],), row['property'], dtype=torch.long).tolist()
    return reaction_tensor

def df_to_dict_results(df):
    """
    Convert a dataframe to a dictionary of results.
    """
    experiment_names = df['experiment_name'].unique()
    results = {}
    for experiment_name in experiment_names:
        results[experiment_name] = df[df['experiment_name'] == experiment_name]
    return results

def jaccard_similarity(pred1, pred2):
    return len(set(pred1).intersection(set(pred2)))/len(set(pred1).union(set(pred2)))

def simplify_metrics(metrics):
    simplified_metrics = {}
    for m in metrics:
        if type(metrics[m])==dict:
            for k in metrics[m]:
                simplified_metrics[m+'_'+str(k)] = metrics[m][k]
        else:
            simplified_metrics[m] = metrics[m]
    return simplified_metrics

def load_single_step_results(experiment_dir: str) -> pd.DataFrame:
    '''
        Load the single-step results from the experiment directory.
    '''
    # read all files
    files = [f for f in os.listdir(experiment_dir) if f.endswith('.csv') and f.startswith('eval')]
    dfs = []
    for file in files:
        df = pd.read_csv(os.path.join(experiment_dir, file))
        # TODO: delete this after running it
        #df['round_trip_accuracy'] = df.apply(lambda x: x['round_trip_accuracy'] | x['topk'], axis=1)
        # df['topk'] = df['topk'].apply(lambda x:  eval(x)[0]).astype(bool)
        # df['pred_tanimoto_to_starting_material'] = df['pred_tanimoto_to_starting_material'].apply(lambda x: eval(x)[0])
        # df['pred_tanimoto_to_target'] = df['pred_tanimoto_to_target'].apply(lambda x: eval(x)[0])
        # df['topk'] = df.apply(
        #     lambda x: compare_reactant_smiles(
        #         x['true_reactants'],
        #         x['reactant_predictions']
        #     ), axis=1)
        # df['round_trip_accuracy'] = df.apply(lambda x: x['product_smi'] in x['round_trip_results'], axis=1)
        # if 'rxn_insight_class' in df.columns:
        #     df.rename(columns={'rxn_insight_class': 'pred_class'}, inplace=True)
        #df.to_csv(os.path.join(experiment_dir, file), index=False)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    return df

def define_property_predictor(config):
    '''
        This function defines the classifier based on the config.
    '''
    vocab = get_vocab_from_trained_model(config.classifier_guidance.onmt_checkpoint_path)
    property_predictor = PropertyPredictor(config, len(vocab))
    checkpoint_path = os.path.join(
        PROJECT_ROOT,
        'checkpoints',
        config.classifier_guidance.checkpoint_path
    )
    property_checkpoint = torch.load(checkpoint_path, map_location=device)
    property_predictor.load_state_dict(property_checkpoint['model_state_dict'])
    property_predictor = property_predictor.to(device)
    property_predictor.eval()
    return property_predictor, property_checkpoint

def define_round_trip_model(config):
    '''
        This function defines the round trip model based on the config.
    '''
    forward_model_dir = os.path.join(
        PROJECT_ROOT,
        'checkpoints',
        config.single_step_evaluation.forward_model_dir
    )
    root_aligned_forward = RootAlignedForwardModel(use_cache=True,
                                                    num_augmentations=config.single_step_evaluation.num_augmentations,
                                                    default_num_results=config.single_step_evaluation.num_results_forward, # 10
                                                    canonicalize_product=True, # it does not matter too much for the forward model, unless want to debug things later
                                                    model_dir=forward_model_dir,
                                                    config=config)
    return root_aligned_forward


def define_single_step_model(
    config,
    conditional_starting_materials=None,
    conditional_targets=None
):
    '''
        This function defines the single step model based on the config.

        Args:
            config: the config object
            conditional_starting_material: the conditional starting material
            conditional_target: the conditional target

        Returns:
            model: the single step model
    '''
    # NOTE: need to keep imports here because some models dont work on lumi (because of dependencies like dgl)
    print(f'======= using model {config.single_step_model.model_type}')
    if config.single_step_model.model_type == 'retroknn' or config.single_step_model.model_type == 'retroknn_typed':
        from multiguide.syntheseus.single_step_models.retroknn_with_reactiontype import RetroKNNWithReactionTypeFilterModel
        model = RetroKNNWithReactionTypeFilterModel(
            model_dir=config.single_step_model.model_dir,
            use_cache=config.single_step_model.use_cache,
            default_num_results=config.single_step_model.default_num_results,
            use_reaction_type_filter=(config.single_step_model.model_type == 'retroknn_typed')
        )
    elif config.single_step_model.model_type == 'rootaligned_original':
        retrosynthetic_model_dir = os.path.join(
            PROJECT_ROOT,
            'checkpoints',  
            config.single_step_model.model_dir
        )
        model = RootAlignedModel(
            use_cache=config.single_step_model.use_cache,
            num_augmentations=config.single_step_model.num_augmentations,
            default_num_results=config.single_step_model.default_num_results, # 10
            model_dir=retrosynthetic_model_dir
        )
    elif config.single_step_model.model_type == 'rootaligned':
        # TODO: remove conditional starting material and target from here, 
        # add to the forward call of the model
        print(f'======= beam size: {config.single_step_model.beam_size}')
        retrosynthetic_model_dir = os.path.join(
            PROJECT_ROOT,
            'checkpoints',  
            config.single_step_model.model_dir
        )
        from multiguide.syntheseus.single_step_models.root_aligned_fixed import RootAlignedFixedModel
        model = RootAlignedFixedModel(
                    use_cache=config.single_step_model.use_cache,
                    num_augmentations=config.single_step_model.num_augmentations,
                    default_num_results=config.single_step_model.default_num_results, # 10
                    model_dir=retrosynthetic_model_dir,
                    beam_size=config.single_step_model.beam_size,
                    config=config,
                    conditional_starting_materials=conditional_starting_materials,
                    conditional_targets=conditional_targets
                )
    elif config.single_step_model.model_type == 'neuralsym':
        model_path = os.path.join(PROJECT_ROOT,
                                    'checkpoints',
                                    config.single_step_model.model_dir)
        templates_path = os.path.join(PROJECT_ROOT,
                                        'data',
                                        'desp_data',
                                        'idx2template_retro.json')
        model = NeuralSymPredictor(use_cache=config.single_step_model.use_cache,
                                   default_num_results=config.single_step_model.default_num_results)
        model.setup(model_path, templates_path)
    elif config.single_step_model.model_type=='localretro' or config.single_step_model.model_type == 'localretro_typed':
        from multiguide.syntheseus.single_step_models.localretro_with_reactiontype import LocalRetroWithReactionTypeFilterModel
        print(f'======= model dir: {config.single_step_model.model_dir}')
        model = LocalRetroWithReactionTypeFilterModel(
            model_dir=config.single_step_model.model_dir,
            use_cache=config.single_step_model.use_cache, default_num_results=config.single_step_model.default_num_results,
            use_reaction_type_filter=(config.single_step_model.model_type == 'localretro_typed')
        )
    elif config.single_step_model.model_type=='graph2edits':
        model = Graph2EditsModel(model_dir=config.single_step_model.model_dir, use_cache=config.single_step_model.use_cache, default_num_results=config.single_step_model.default_num_results)
    elif config.single_step_model.model_type=='megan':
        model = MEGANModel(model_dir=config.single_step_model.model_dir, use_cache=config.single_step_model.use_cache, default_num_results=config.single_step_model.default_num_results)
    elif config.single_step_model.model_type=='mhnreact' or config.single_step_model.model_type == 'mhnreact_typed':
        from multiguide.syntheseus.single_step_models.mhnreact_with_reactiontype import MHNreactWithReactionTypeFilterModel
        model = MHNreactWithReactionTypeFilterModel(
            model_dir=os.path.join(PROJECT_ROOT, 'checkpoints', config.single_step_model.model_dir),
            use_cache=config.single_step_model.use_cache, default_num_results=config.single_step_model.default_num_results,
            filter_by_reaction_type=config.single_step_model.filter_by_reaction_type if config.single_step_model.model_type == 'mhnreact_typed' else None
        )
    elif config.single_step_model.model_type=='gln' or config.single_step_model.model_type == 'gln_typed':
        from multiguide.syntheseus.single_step_models.gln_with_reactiontype import GLNModelWithReactionTypeFilterModel
        model = GLNModelWithReactionTypeFilterModel(
            model_dir=config.single_step_model.model_dir, use_cache=config.single_step_model.use_cache, 
            default_num_results=config.single_step_model.default_num_results,
            dataset_name='typed_schneider50k' if config.single_step_model.model_type == 'gln_typed' else 'schneider50k'
        )
    elif config.single_step_model.model_type=='chemformer':
        model = ChemformerModel(model_dir=config.single_step_model.model_dir, use_cache=config.single_step_model.use_cache, default_num_results=config.single_step_model.default_num_results)
    else:
        raise ValueError(f'Invalid model name: {config.single_step_model.model_type}')
    return model

def process_results_df(results: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Process the results dataframe"""
    for exp_name, steps in results.items():
        for step_idx, df in steps.items():
            df['topk'] = df.apply(lambda x: compare_reactant_smiles(x['true_reactants'], x['reactant_predictions']), axis=1)
            results[exp_name][step_idx] = df
    return results

def extract_reaction_idx_from_name(exp_name: str) -> int:
    """
    Extract reaction index from experiment name using regex.
    Looks for pattern reaction(int) in the experiment name.
    """
    import re
    
    # Look for pattern reaction followed by digits
    match = re.search(r'reaction(\d+)', exp_name)
    if match:
        index = int(match.group(1))
        print(f'Extracted reaction index: {index}')
        return index
    else:
        print(f'Warning: Could not extract reaction index from {exp_name}')
        return 0

def pick_starting_material(main_target: str, starting_material: str) -> str:
    """
    Pick the best starting material for a target.
    Replace this with your existing logic.
    """
    # if len(starting_materials)>1:
    #     print(f'Currently we handle only one starting material for a target')
    #starting_material = starting_materials[0]
    similarity_target_to_starting_material = get_similarity(main_target,
                                                            starting_material,
                                                            'tanimoto', 
                                                            1)
    similarity_and_num_atoms = [sm + (Chem.MolFromSmiles(sm[1]).GetNumAtoms(),) for sm in similarity_target_to_starting_material]
    # get the heaviest + most similar starting material to target
    heaviest_starting_material = sorted(similarity_and_num_atoms, key=lambda x: (x[3], x[2]), reverse=True)[0][1]

    return heaviest_starting_material

