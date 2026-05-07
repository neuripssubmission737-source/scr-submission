import os
import time
import json
import inspect
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from syntheseus import Molecule
from syntheseus.reaction_prediction.inference import RootAlignedModel, RetroKNNModel

from multiguide.helpers import PROJECT_ROOT, device
from multiguide.dataset.helpers import get_vocab_from_trained_model, turn_seq_to_ids
from multiguide.dataset.helpers import PropertyPredictor
from multiguide.dataset.helpers import turn_results_to_mol_smiles
from multiguide.dataset.helpers import clear_atom_map
from multiguide.dataset.helpers import remove_dative_bonds, remove_dative_bonds_one_molecule
from multiguide.dataset.helpers import get_tanimoto, compare_reactant_smiles, class_to_idx
from multiguide.syntheseus.single_step_models.root_aligned_forward import RootAlignedForwardModel
from multiguide.syntheseus.single_step_models.neural_sym import NeuralSymPredictor
from multiguide.dataset.helpers import get_rxn_insight_info

def predict_precursors_for_batch(
    model,
    config,
    reaction_batch,
    conditional_starting_material=None,
    conditional_target=None
):
    '''
        This function gets the results for one batch of reactions.

        Args:
            config: the config object
            reaction_batch: the batch of reactions
            conditional_starting_material: the conditional starting material
            conditional_target: the conditional target

        Returns:
            results_smiles: the results as SMILES strings
    '''
    mols = [Molecule(reaction.product, canonicalize=False) for reaction in reaction_batch]
    print(f'mols: {[mol.smiles for mol in mols]}')
    target_classes = torch.tensor([reaction.target_class for reaction in reaction_batch])
    if config.classifier_guidance.name=='similarity' or config.classifier_guidance.property == 'tanimoto_and_reaction_type':
        # Pass raw SMILES so root_aligned_fixed.py can tokenize them correctly.
        # The tanimoto predictor expects: partial_reactant + <unk> + product + <unk> + conditional_smiles
        # Using original_starting_material (raw SMILES) avoids the '<s>...<unk>' prefix/suffix added for
        # the old sequential format.
        conditional_starting_materials = [reaction.original_starting_material for reaction in reaction_batch]
        conditional_targets = [reaction.conditional_target for reaction in reaction_batch]
    else:
        conditional_starting_materials = None
        conditional_targets = None
    target_classes = target_classes.to(device)
    print(f'default num results: {config.single_step_model.default_num_results}')
    if config.single_step_model.model_type == 'rootaligned':
        results = model(
            mols,
            num_results=config.single_step_model.default_num_results,
            reaction_types=target_classes,
            conditional_starting_materials=conditional_starting_materials,
            conditional_targets=conditional_targets
        )
    elif config.single_step_model.model_type in [
        'gln_typed', 'localretro_typed', 'retroknn_typed'
    ]:
        target_class_str = [str(reaction.target_class) for reaction in reaction_batch]
        print(f'running inference with model {config.single_step_model.model_type}, target_class_str: {target_class_str}')
        results = model(
            mols,
            num_results=config.single_step_model.default_num_results,
            reaction_types=target_class_str
        )
    else:
        results = model(
            mols,
            num_results=config.single_step_model.default_num_results
        )
    results_smiles = turn_results_to_mol_smiles(results)
    return results_smiles

def evaluate_precursors_for_batch(
    df, 
    config,
    property_predictor,
    property_checkpoint,
    round_trip_model
):
    '''
        This function evaluates the results for one batch.
    '''
    # NOTE: this first check is more relevant to search-based multi step synthesis
    if 'true_product_cano' in df.columns:
        df['product_matches'] = df.apply(lambda x: x['true_product_cano'] == x['product_smi'], axis=1)
    # remove dative bonds, they cause issues in some versions of rdkit
    df['reactant_predictions'] = df['reactant_predictions'].apply(lambda x: remove_dative_bonds_one_molecule(
        x,
        canonicalize=config.classifier_guidance.canonicalize_product
    ))
    # check if the predicted reactants are bb
    bb_path = os.path.join(
        PROJECT_ROOT,
        'data', 
        'desp_data', 
        'canon_building_block_mol2idx_no_isotope.json'
    )
    bbs = json.load(open(bb_path, 'r', encoding='utf-8'))
    df['all_pred_reactants_are_bbs'] = df['reactant_predictions'].apply(
        lambda x: all(m in bbs for m in x.split('.'))
    )
    # compute pred tanimoto to target
    df['pred_tanimoto_to_target'] = df.apply(
        lambda x: get_tanimoto(
                x['reactant_predictions'],
                x['original_target']
        ) if x['original_target'] is not None else -1
        , axis=1
    )
    # compute pred tanimoto to starting material
    df['pred_tanimoto_to_starting_material'] = df.apply(
        lambda x: get_tanimoto(
                x['reactant_predictions'],
                x['original_starting_material']
        ) if x['original_starting_material'] is not None else -1
        , axis=1
    )
    # compute pred tanimoto to route starting material
    if 'route_most_starting_material' in df.columns:
        df['pred_tanimoto_to_route_starting_material'] = df.apply(
            lambda x: get_tanimoto(
                    x['reactant_predictions'],
                    x['route_most_starting_material']
            ) if pd.notna(x.get('route_most_starting_material')) else -1
            , axis=1
        )
    # compute pred tanimoto to immediate starting material
    if 'immediate_most_starting_material' in df.columns:
        df['pred_tanimoto_to_immediate_starting_material'] = df.apply(
            lambda x: get_tanimoto(
                    x['reactant_predictions'],
                    x['immediate_most_starting_material']
            ) if pd.notna(x.get('immediate_most_starting_material')) else -1
            , axis=1
        )
    df['topk'] = df.apply(
        lambda x: compare_reactant_smiles(x['true_reactants'], x['reactant_predictions']), axis=1
    )
    # classifier score
    all_smiles = df['reactant_predictions'].tolist()
    if property_predictor is not None:
        outputs, confidences = get_classifier_scores_batch(all_smiles, config, property_predictor, property_checkpoint, batch_size=2048)
        df['classifier_output'] = outputs
        df['classifier_confidence'] = confidences
    else:
        df['classifier_output'] = -1
        df['classifier_confidence'] = -1
    # round trip results
    print(f'len(all_smiles): {len(all_smiles)}')
    round_trip_results = get_forward_predictions_for_batch(all_smiles, config, round_trip_model, batch_size=config.single_step_evaluation.round_trip_batch_size)
    print(f'len(round_trip_results): {len(round_trip_results)}')
    print(f'df.shape: {df.shape}')
    df['round_trip_results'] = round_trip_results
    df['round_trip_results'] = df['round_trip_results'].apply(lambda x: [clear_atom_map(smi) for smi in x])
    df['round_trip_accuracy'] = df.apply(
        lambda x: (clear_atom_map(x['product_smi']) in x['round_trip_results']) or x['topk'], axis=1
    )
    # rxn_insight info
    df['rxn_insight_info'] = df.apply(
        lambda x: get_rxn_insight_info(x['reactant_predictions']+'>>'+x['product_smi']), axis=1
    )
    df['rxn_insight_NAME'] = df['rxn_insight_info'].apply(
        lambda x: x['NAME'] if x is not None else None
    )
    df['pred_class'] = df['rxn_insight_info'].apply(
        lambda x: class_to_idx[x['CLASS']] if x is not None else None
    )
    return df

def get_forward_predictions_for_batch(
    predictions, 
    config, 
    root_aligned_forward,
    batch_size=32
):
    '''
        This function gets the forward predictions for a batch of reactions.
        Args:
            predictions: the list of predictions
            config: the config object
            batch_size: the batch size
        Returns:
            forward_predictions: the list of forward predictions
    '''
    # NOTE: this is a forward model, so we input the reactants as our product, and the product in the reactants field
    print('============ get_round_trip_results,'+\
          f'config.single_step_evaluation.num_results_forward: {config.single_step_evaluation.num_results_forward},'+\
          f' config.single_step_evaluation.num_augmentations: {config.single_step_evaluation.num_augmentations}')
    # process predictions in batches
    round_trip_results = []
    print(f'============ get_round_trip_results, len(predictions): {len(predictions)}, batch_size: {batch_size}')
    for i in range(0, len(predictions), batch_size):
        print(f'============ get_round_trip_results, i: {i}, batch_size: {batch_size}')
        batch = predictions[i:i+batch_size]
        try:
            with torch.no_grad():
                out = root_aligned_forward([Molecule(mol) for mol in batch],
                                            num_results=config.single_step_evaluation.num_results_forward)
        except Exception as e:
            print(f'Error getting round trip results for batch {i}: {e}')
            out = ['N']*len(batch)
        round_trip_results.extend(out)
    round_trip_results_smiles = turn_results_to_mol_smiles(round_trip_results)
    return round_trip_results_smiles

def compute_topk_accuracy(
    results, true_reactants, topk=None
):
    '''
    results: list of strings
    true_reactants: string representing true reactants
    topk: dict of ints
    '''
    if topk is None:
        topk = {1: 0, 3: 0, 5: 0, 10: 0}
    for key in topk.keys():
        if true_reactants in results[:key]:
            topk[key] += 1
            break
    return topk

def compute_average_topk_and_coverage(
    df, num_products,  topk_key='new_topk', coverage_key='round_trip_accuracy'
):
    '''
        Compute the average topk and roundtrip accuracy for the dataframe.
    '''
    topk = {1: 0, 3: 0, 5: 0, 10: 0, 50: 0, 100: 0}
    # Original logic for exact matches
    topk_with_rank = df.groupby('product_smi').apply(
            lambda x: pd.DataFrame({topk_key: x.reset_index(drop=True)[topk_key]==1}),
            include_groups=False
        ).reset_index()
    topk_matches_df = topk_with_rank[topk_with_rank[topk_key]]
    if len(topk_matches_df)>0:
        for k in topk:
            topk[k] = topk_matches_df[topk_matches_df['level_1']+1<=k].shape[0]/num_products
    coverage = {1: 0, 3: 0, 5: 0, 10: 0}
    # For round-trip: check if ANY top-k prediction succeeds per product
    for k in coverage:
        product_success = df.groupby('product_smi').apply(
            lambda x: (x.head(k)[coverage_key] == 1).any(),
            include_groups=False
        )
        coverage[k] = product_success.mean()
    return topk, coverage

def get_classifier_score(
    smiles, config
):
    '''
        This function gets the classifier score for a list of SMILES strings.

        Args:
            smiles: the list of SMILES strings
            config: the config object

        Returns:
            output: the classifier output
            confidence: the classifier confidence
    '''
    vocab = get_vocab_from_trained_model(config.classifier_guidance.onmt_checkpoint_path)
    all_seq_ids = []
    if len(smiles)==0:
        return None, None
    non_parsed_smi = []
    for smi_idx, smi in enumerate(smiles):
        ids = turn_seq_to_ids(smi, onmt_checkpoint_path=config.classifier_guidance.onmt_checkpoint_path)
        if ids is None:
            print(f'ids is None for smiles {smi} at index {smi_idx}')
            non_parsed_smi.append(smi_idx)
            #continue
            ids = [vocab.index('<unk>')]*10 
            print(f'ids {ids} for smiles {smi}')
        all_seq_ids.append(torch.tensor(ids))
    # if len(all_seq_ids)==0:
    #     return [-1]*len(smiles), [-1]*len(smiles)
    #seq_ids = [turn_seq_to_ids(smi, onmt_checkpoint_path=config.classifier_guidance.onmt_checkpoint_path) for smi in smiles]
    # pad
    print(f'all_seq_ids {len(all_seq_ids)} in get_classifier_score')
    if len(all_seq_ids)==1:
        seq_ids = ids
    seq_ids = torch.nn.utils.rnn.pad_sequence(all_seq_ids,
                                              batch_first=True,
                                              padding_value=vocab.index('<blank>'))
    property_model = PropertyPredictor(config, len(vocab))
    # load checkpoint
    checkpoint_path = os.path.join(PROJECT_ROOT,
                                   'checkpoints',
                                   config.classifier_guidance.checkpoint_path)
    property_checkpoint = torch.load(checkpoint_path, map_location=device)
    property_model.load_state_dict(property_checkpoint['model_state_dict'])
    property_model = property_model.to(device)
    property_model.eval()
    with torch.no_grad():
        seq_ids = seq_ids.to(device)
        out = property_model(seq_ids)
        if not config.classifier_guidance.as_regression:
            confidence, output = F.softmax(out, dim=1).max(dim=1)
            confidence[non_parsed_smi] = -1
            output[non_parsed_smi] = -1
        else:
            confidence = -1*np.ones(len(smiles))
            output = out
            if config.classifier_guidance.normalize_prediction:
                output = output*property_checkpoint['target_std'] + property_checkpoint['target_mean']
            output[non_parsed_smi] = -1
    return output, confidence

def get_classifier_scores_batch(
    smiles_list, 
    config, 
    property_model,
    property_checkpoint,
    batch_size=32
):
    """
    Compute classifier scores for a list of SMILES in batches.
    
    Args:
        smiles_list: List of SMILES strings
        config: Configuration object
        batch_size: Batch size for processing
    
    Returns:
        outputs: List of predictions
        confidences: List of confidence scores (None if regression)
    """
    if len(smiles_list) == 0:
        return [], []
    vocab = get_vocab_from_trained_model(config.classifier_guidance.onmt_checkpoint_path)
    # Load model once
    all_outputs = []
    all_confidences = []
    # Process in batches
    for i in range(0, len(smiles_list), batch_size):
        batch_smiles = smiles_list[i:i+batch_size]
        # Convert SMILES to IDs
        non_parsed_smi = []
        batch_seq_ids = []
        for smi_idx, smi in enumerate(batch_smiles):
            ids = turn_seq_to_ids(
                smi,
                onmt_checkpoint_path=config.classifier_guidance.onmt_checkpoint_path
            )
            if ids is None:
                non_parsed_smi.append(smi_idx)
                print(f'ids is None for smiles {smi} at index {smi_idx}')
                ids = [vocab.index('<unk>')] * 10
                print(f'ids {ids} for smiles {smi}')
            batch_seq_ids.append(torch.tensor(ids))
        # Pad sequences
        seq_ids = torch.nn.utils.rnn.pad_sequence(
            batch_seq_ids,
            batch_first=True,
            padding_value=vocab.index('<blank>')
        )
        # Get predictions
        with torch.no_grad():
            seq_ids = seq_ids.to(device)
            out = property_model(seq_ids)
            if not config.classifier_guidance.as_regression:
                confidence, output = F.softmax(out, dim=1).max(dim=1)
                confidence[non_parsed_smi] = -1
                output[non_parsed_smi] = -1
            else:
                confidence = -1*torch.ones(len(batch_smiles))
                output = out.squeeze(-1)
                if config.classifier_guidance.normalize_prediction:
                    output = output*property_checkpoint['target_std']+property_checkpoint['target_mean']
                output[non_parsed_smi] = -1
            all_confidences.extend(confidence.cpu().tolist())
            all_outputs.extend(output.cpu().tolist())
    return all_outputs, all_confidences

def get_results_and_evaluate_for_one_molecule(
    config,
    conditional_starting_material=None,
    conditional_target=None
):
    '''
        This function runs the single step evaluation for one molecule.
    '''
    config.classifier_guidance.target_class_index = config.single_step_evaluation.rxn_class
    target_property = config.single_step_evaluation.rxn_class
    reactant_predictions = get_retrosynthetic_results(
        config,
        config.single_step_evaluation.product_smi,
        conditional_starting_material=conditional_starting_material,
        conditional_target=conditional_target
    )
    reactant_predictions = reactant_predictions[0]
    print(f'======= device: {device}')
    torch.cuda.reset_peak_memory_stats(device=device)
    start_time = time.time()
    df = single_step_evaluation_of_one_molecule(
        config=config,
        reactant_predictions=reactant_predictions,
        product_smi=config.single_step_evaluation.product_smi,
        true_reactants=config.single_step_evaluation.true_reactants,
        target_property=target_property
    )
    print(f'======= evaluation time: {time.time() - start_time} seconds')
    peak_mb = torch.cuda.max_memory_allocated(device=device) / 1024**2
    total_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
    print(f"\n=== PEAK MEMORY FOR ONE PRODUCT ===")
    print(f"Peak: {peak_mb:.0f}MB / {total_mb:.0f}MB ({100*peak_mb/total_mb:.1f}%)")
    print(f"Estimated batch size: {int(0.8 * total_mb / peak_mb)} products")
    return df

def get_retrosynthetic_results(
    config, product_smi, conditional_starting_material=None, conditional_target=None
):
    '''
        This function gets the retrosynthetic results for one molecule.
        Args:
            config: the config object
            product_smi: the product SMILES string
            conditional_starting_material: the conditional starting material
            conditional_target: the conditional target
        Returns:
            retrosynthetic_results: the list of retrosynthetic results
    '''
    mol = Molecule(product_smi)
    retrosynthetic_model_dir = os.path.join(
        PROJECT_ROOT,
        'checkpoints',  
        config.single_step_model.model_dir
    )
    # TODO: add other models here based on config.single_step_model.name
    if config.single_step_model.model_type == 'retroknn':
        model = RetroKNNModel(
            use_cache=True,
            default_num_results=config.single_step_model.default_num_results,
            model_dir=retrosynthetic_model_dir,
            device=device
        )
    elif config.single_step_model.model_type == 'rootaligned_original':
        model = RootAlignedModel(
            use_cache=True,
            num_augmentations=config.single_step_model.num_augmentations,
            default_num_results=config.single_step_model.default_num_results, # 10
            model_dir=retrosynthetic_model_dir
        )
    elif config.single_step_model.model_type == 'rootaligned':
        from multiguide.syntheseus.single_step_models.root_aligned_fixed import RootAlignedFixedModel
        model = RootAlignedFixedModel(use_cache=True,
                                        num_augmentations=config.single_step_model.num_augmentations,
                                        default_num_results=config.single_step_model.default_num_results, # 10
                                        model_dir=retrosynthetic_model_dir,
                                        config=config,
                                        conditional_starting_material=conditional_starting_material,
                                        conditional_target=conditional_target)
    elif config.single_step_model.model_type == 'neuralsym':
        model_path = os.path.join(PROJECT_ROOT,
                                'checkpoints',
                                config.single_step_model.model_dir)
        templates_path = os.path.join(PROJECT_ROOT,
                                        'data',
                                        'desp_data',
                                        'idx2template_retro.json')
        model = NeuralSymPredictor(use_cache=True,
                                   default_num_results=config.single_step_model.default_num_results)
        model.setup(model_path, templates_path)
    else:
        raise ValueError(f'Invalid model name: {config.single_step_model.model_type}')
    results = model([mol], num_results=config.single_step_model.default_num_results)
    results_smiles = turn_results_to_mol_smiles(results)
    return results_smiles

def single_step_evaluation_of_one_molecule(
    config,
    reactant_predictions,
    product_smi,
    true_reactants,
    target_property
):
    '''
        This function evaluates the single step evaluation for one molecule.

        config: the config object
        reactant_predictions: a list of reactant predictions
        product_smi: the product SMILES string
        true_reactants: the true reactants SMILES string
    '''
    # evaluate with classifier score
    # remove dative bonds
    # TODO: remove this side effect later
    #if not config.classifier_guidance.as_regression:
    path = os.path.join(
        PROJECT_ROOT,
        'data', 
        'desp_data', 
        'canon_building_block_mol2idx_no_isotope.json'
    )
    bbs = json.load(open(path, 'r', encoding='utf-8'))
    true_tanimoto_to_starting_material = get_tanimoto(
        true_reactants,
        config.single_step_evaluation.original_starting_material
    )
    if config.single_step_evaluation.original_target:
        true_tanimoto_to_target = get_tanimoto(
            true_reactants,
            config.single_step_evaluation.original_target
    )
    else:
        true_tanimoto_to_target = -1
    config.classifier_guidance.target_class_index = target_property
    reactant_predictions = remove_dative_bonds(reactant_predictions)
    if len(reactant_predictions)==0:
        print(f'Found no reactant predictions for product {product_smi}')
        df_dict = {}
    else:
        if config.single_step_evaluation.compute_classifier_score:
            output, confidence = get_classifier_score(reactant_predictions, config)
        else:
            output = None
            confidence = None
        print(f'classifier score: {output}, confidence: {confidence}')
        results_as_rxn_smiles = [
            reactant_prediction + '>>' + product_smi
            for reactant_prediction in reactant_predictions
        ]
        rxn_insight_info = [get_rxn_insight_info(result) for result in results_as_rxn_smiles]
        print(f'rxn insight info: {rxn_insight_info}')
        # update df with rxn insight info
        # NOTE: {1: 0} because we're checking each reactant individually.
        if true_reactants:
            # automatically returns a dict for each reactant prediction (a list of dicts)
            topk = [
                compute_topk_accuracy([pred], true_reactants, topk={1: 0})
                for pred in reactant_predictions
            ]
        else:
            topk = [-1]*len(reactant_predictions)
        # adapt the code from rsmiles
        round_trip_results = get_round_trip_results(
            reactant_predictions,
            config
        )
        # NOTE: {1: 0, 3: 0, 5: 0, 10: 0} because we get a list of potential products from the round trip model
        # round_trip_results is a list of round_trip predictions (i.e. products) for each reactant prediction
        round_trip_accuracy = [
            compute_topk_accuracy(
                round_trip_result,
                product_smi, topk={1: 0, 3: 0, 5: 0, 10: 0}
            )
            for round_trip_result in round_trip_results
        ]
        print(f'round trip accuracy: {round_trip_accuracy}')
        # add all results to a df and save in a file
        df_dict = {}
        df_dict['product_smi'] = [product_smi]*len(reactant_predictions)
        if true_reactants:
            df_dict['true_reactants'] = [true_reactants]*len(reactant_predictions)
        else:
            df_dict['true_reactants'] = [-1]*len(reactant_predictions)
        df_dict['target_class'] = [target_property]*len(reactant_predictions)
        df_dict['reactant_predictions'] = reactant_predictions
        df_dict['classifier_property'] = [
            config.classifier_guidance.property
        ]*len(reactant_predictions)
        if confidence is not None:
            df_dict['classifier_score'] = confidence.tolist()
        else:
            df_dict['classifier_score'] = [-1]*len(reactant_predictions)
        if output is not None:
            df_dict['classifier_output'] = output.tolist()
        else:
            df_dict['classifier_output'] = [-1]*len(reactant_predictions)
        df_dict['round_trip_results'] = round_trip_results
        if rxn_insight_info is not None:
            df_dict['rxn_insight_NAME'] = [
                info['NAME']
                if info is not None
                else ''
                for info in rxn_insight_info
            ]
            df_dict['pred_class'] = [
                class_to_idx[info['CLASS']]
                if info is not None
                else -1
                for info in rxn_insight_info
            ]
        else:
            df_dict['rxn_insight_NAME'] = [-1]*len(reactant_predictions)
            df_dict['pred_class'] = [-1]*len(reactant_predictions)
        df_dict['true_tanimoto_to_target'] = [true_tanimoto_to_target]*len(reactant_predictions)
        if config.single_step_evaluation.original_target:
            df_dict['pred_tanimoto_to_target'] = [
                get_tanimoto(
                    reactant_prediction,
                    config.single_step_evaluation.original_target
                )
                for reactant_prediction in reactant_predictions
            ]
        else:
            df_dict['pred_tanimoto_to_target'] = [-1]*len(reactant_predictions)
        df_dict['true_tanimoto_to_starting_material'] = [
            true_tanimoto_to_starting_material
        ]*len(reactant_predictions)
        df_dict['pred_tanimoto_to_starting_material'] = [
            get_tanimoto(
                reactant_prediction,
                config.single_step_evaluation.original_starting_material
            )
            for reactant_prediction in reactant_predictions
        ]
        df_dict['topk_detailed'] = topk
        df_dict['topk'] = [
            compare_reactant_smiles(true_reactants, reactant_prediction)
            for reactant_prediction in reactant_predictions
        ]
        df_dict['round_trip_accuracy_detailed'] = round_trip_accuracy
        df_dict['round_trip_accuracy'] = [
            product_smi in round_trip_results_for_one_pred_reactant
            for round_trip_results_for_one_pred_reactant in round_trip_results
        ]
        df_dict['rxn_insight_info'] = rxn_insight_info
        df_dict['all_pred_reactants_are_bbs'] = [
            all(m in bbs for m in reactant_prediction.split('.'))
            for reactant_prediction in reactant_predictions
        ]
    return df_dict
