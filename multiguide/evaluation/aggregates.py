'''
    This file contains the functions to aggregate the manual synthesis results.
'''
from typing import List, Dict, Tuple, Any, Optional
from collections import defaultdict
from typing import Optional, Union, Literal
import json
import os
import re
import numpy as np
import pandas as pd

from multiguide.evaluation.helpers import simplify_metrics, df_to_dict_results
from multiguide.evaluation.route_metrics import calculate_route_completion_rates
from multiguide.evaluation.reaction_metrics import compute_average_topk_and_coverage, compute_topk_accuracy
from multiguide.dataset.helpers import class_to_idx

def _calculate_per_experiment_metrics(
    df: pd.DataFrame,
    total_samples_per_product: int = 100,
    total_products: int = 640,
    filter_by: str = 'pred_class',
    all_products: List[str] = None,
    tanimoto_threshold: float = 0.2
) -> Dict[str, float]:
    """Helper function to calculate metrics for a single experiment DataFrame"""
    #print('calling calculate, df.shape:', df.shape)
    metrics = {}
    total_samples = len(df)
    if total_samples == 0:
        return {'total_samples': 0}
    # Basic counts
    metrics['total_samples'] = total_samples
    # Count unique products
    if 'product_smi' in df.columns:
        metrics['total_products'] = total_products
        metrics['avg_samples_per_product'] = df.groupby('product_smi').size().reindex(all_products, fill_value=0).mean()
        metrics['perc_samples_per_product'] = metrics['avg_samples_per_product'] / total_samples_per_product
    # Exact match accuracy (sample level)
    if 'topk' in df.columns:
        # select on topk by product
        exact_matches = df['topk'].sum()
        metrics['sample_exact_match_accuracy'] = exact_matches / total_samples
        # Product-level exact match
        if 'product_smi' in df.columns:
            products_with_exact_match = df[df['topk']]['product_smi'].nunique()
            metrics['products_with_exact_match'] = products_with_exact_match
            metrics['percentage_products_with_exact_match'] = products_with_exact_match / total_products if total_products > 0 else None
    # Exact match accuracy after filtering
    if 'topk' in df.columns and filter_by is not None:
        # select on topk by product
        if filter_by == 'reaction_type':
            filtered_df = df[df['pred_class'] == df['target_class']]
        elif filter_by == 'tanimoto_immediate':
            filtered_df = df[df['pred_tanimoto_to_target'] > tanimoto_threshold]
        else:
            raise ValueError(f'Filter by {filter_by} not supported')
        exact_matches = filtered_df['topk'].sum()
        metrics['sample_exact_match_accuracy_after_filtering'] = exact_matches / total_samples
        # Product-level exact match
        if 'product_smi' in df.columns:
            products_with_exact_match = filtered_df[filtered_df['topk']]['product_smi'].nunique()
            metrics['products_with_exact_match_after_filtering'] = products_with_exact_match
            metrics['percentage_products_with_exact_match_after_filtering'] = products_with_exact_match / total_products if total_products > 0 else 0
    # Class accuracy (sample level)
    if 'pred_class' in df.columns and 'target_class' in df.columns:
        class_matches = (df['pred_class'] == df['target_class']).sum()
        metrics['sample_class_accuracy'] = class_matches / total_samples
        # Product-level class accuracy
        if 'product_smi' in df.columns:
            products_with_class_correct = df[df['pred_class'] == df['target_class']]['product_smi'].nunique()
            metrics['products_with_class_correct_samples'] = products_with_class_correct
            metrics['percentage_products_with_class_correct'] = products_with_class_correct / total_products if total_products > 0 else 0
            # Average class-correct samples per product
            class_correct_per_product = df[df['pred_class'] == df['target_class']].groupby('product_smi').size().reindex(all_products, fill_value=0)
            metrics['avg_class_correct_samples_per_product'] = class_correct_per_product.mean() if len(class_correct_per_product) > 0 else 0
            metrics['perc_class_correct_samples_per_product'] = metrics['avg_class_correct_samples_per_product'] / total_samples_per_product
    # pred class and round trip accuracy
    if 'pred_class' in df.columns and 'round_trip_accuracy' in df.columns:
        class_and_round_trip_correct = (df['pred_class'] == df['target_class']) & df['round_trip_accuracy']
        metrics['sample_class_and_round_trip_correct'] = class_and_round_trip_correct.sum() / total_samples
        # Product-level class and round trip accuracy
        if 'product_smi' in df.columns:
            products_with_class_and_round_trip_correct = df[class_and_round_trip_correct]['product_smi'].nunique()
            metrics['products_with_class_and_round_trip_correct_samples'] = products_with_class_and_round_trip_correct
            #print(f'products_with_class_and_round_trip_correct {products_with_class_and_round_trip_correct} total_products {total_products}')
            metrics['percentage_products_with_class_and_round_trip_correct'] = products_with_class_and_round_trip_correct / total_products if total_products > 0 else 0
            # Average class-and-round-trip-correct samples per product
            class_and_round_trip_correct_per_product = df[class_and_round_trip_correct].groupby('product_smi').size().reindex(all_products, fill_value=0)
            metrics['avg_class_and_round_trip_correct_samples_per_product'] = class_and_round_trip_correct_per_product.mean() if len(class_and_round_trip_correct_per_product) > 0 else 0
            metrics['perc_class_and_round_trip_correct_samples_per_product'] = metrics['avg_class_and_round_trip_correct_samples_per_product'] / total_samples_per_product
    # pred class and rxn name accuracy
    if 'pred_class' in df.columns and 'rxn_insight_NAME' in df.columns:
        class_and_name_correct = (df['pred_class'] == df['target_class']) & ((df['rxn_insight_NAME'] != '') & (df['rxn_insight_NAME'] != 'OtherReaction'))
        metrics['sample_class_and_name_correct'] = class_and_name_correct.sum() / total_samples
        # Product-level class and name accuracy
        if 'product_smi' in df.columns:
            products_with_class_and_name_correct = df[class_and_name_correct]['product_smi'].nunique()
            metrics['products_with_class_and_name_correct_samples'] = products_with_class_and_name_correct
            metrics['percentage_products_with_class_and_name_correct'] = products_with_class_and_name_correct / total_products if total_products > 0 else 0
            # Average class-and-name-correct samples per product
            class_and_name_correct_per_product = df[class_and_name_correct].groupby('product_smi').size().reindex(all_products, fill_value=0)
            metrics['avg_class_and_name_correct_samples_per_product'] = class_and_name_correct_per_product.mean() if len(class_and_name_correct_per_product) > 0 else 0
            metrics['perc_class_and_name_correct_samples_per_product'] = metrics['avg_class_and_name_correct_samples_per_product'] / total_samples_per_product
    # RXN name accuracy (sample level)
    if 'rxn_insight_NAME' in df.columns:
        name_matches = ((df['rxn_insight_NAME'] != '') &
                       (df['rxn_insight_NAME'] != 'OtherReaction')).sum()
        metrics['sample_rxn_name_accuracy'] = name_matches / total_samples
        # Product-level rxn name accuracy
        if 'product_smi' in df.columns:
            rxn_name_correct_mask = (df['rxn_insight_NAME'] != '') & (df['rxn_insight_NAME'] != 'OtherReaction')
            products_with_rxn_name_correct = df[rxn_name_correct_mask]['product_smi'].nunique()
            metrics['products_with_rxn_name_correct_samples'] = products_with_rxn_name_correct
            metrics['percentage_products_with_rxn_name_correct'] = products_with_rxn_name_correct / total_products if total_products > 0 else 0
            # Average rxn-name-correct samples per product
            rxn_name_correct_per_product = df[rxn_name_correct_mask].groupby('product_smi').size().reindex(all_products, fill_value=0)
            metrics['avg_rxn_name_correct_samples_per_product'] = rxn_name_correct_per_product.mean() if len(rxn_name_correct_per_product) > 0 else 0
            metrics['perc_rxn_name_correct_samples_per_product'] = metrics['avg_rxn_name_correct_samples_per_product'] / total_samples_per_product
    # Round trip accuracy (sample level)
    if 'round_trip_accuracy' in df.columns:
        round_trip_matches = df['round_trip_accuracy'].sum()
        metrics['sample_round_trip_accuracy'] = round_trip_matches / total_samples
        # Product-level round trip accuracy
        if 'product_smi' in df.columns:
            products_with_round_trip_correct = df[df['round_trip_accuracy']]['product_smi'].nunique()
            metrics['products_with_round_trip_correct_samples'] = products_with_round_trip_correct
            metrics['percentage_products_with_round_trip_correct'] = products_with_round_trip_correct / total_products if total_products > 0 else 0
            # Average round-trip-correct samples per product
            round_trip_correct_per_product = df[df['round_trip_accuracy']].groupby('product_smi').size().reindex(all_products, fill_value=0)
            metrics['avg_round_trip_correct_samples_per_product'] = round_trip_correct_per_product.mean() if len(round_trip_correct_per_product) > 0 else 0
            metrics['perc_round_trip_correct_samples_per_product'] = metrics['avg_round_trip_correct_samples_per_product'] / total_samples_per_product
    # Round trip accuracy (sample level) filtered
    if 'round_trip_accuracy' in df.columns and filter_by is not None:
        if filter_by == 'reaction_type':
            filtered_df = df[df['pred_class'] == df['target_class']]
        elif filter_by == 'tanimoto_immediate':
            filtered_df = df[df['pred_tanimoto_to_target'] > tanimoto_threshold]
        else:
            raise ValueError(f'Filter by {filter_by} not supported')
        round_trip_matches = filtered_df['round_trip_accuracy'].sum()
        metrics['sample_round_trip_accuracy_after_filtering'] = round_trip_matches / total_samples
        # Product-level round trip accuracy
        if 'product_smi' in filtered_df.columns:
            products_with_round_trip_correct = filtered_df[filtered_df['round_trip_accuracy']]['product_smi'].nunique()
            metrics['products_with_round_trip_correct_samples_after_filtering'] = products_with_round_trip_correct
            metrics['percentage_products_with_round_trip_correct_after_filtering'] = products_with_round_trip_correct / total_products if total_products > 0 else 0
            # Average round-trip-correct samples per product
            round_trip_correct_per_product = filtered_df[filtered_df['round_trip_accuracy']].groupby('product_smi').size().reindex(all_products, fill_value=0)
            metrics['avg_round_trip_correct_samples_per_product_after_filtering'] = round_trip_correct_per_product.mean() if len(round_trip_correct_per_product) > 0 else 0
            metrics['perc_round_trip_correct_samples_per_product_after_filtering'] = metrics['avg_round_trip_correct_samples_per_product_after_filtering'] / total_samples_per_product
    # Tanimoto metrics (continuous values)
    if 'pred_tanimoto_to_starting_material' in df.columns:
        valid_mask = df['pred_tanimoto_to_starting_material'].notna()
        if valid_mask.sum() > 0:
            metrics['avg_tanimoto_to_starting'] = df.loc[valid_mask, 'pred_tanimoto_to_starting_material'].mean()
            metrics['max_tanimoto_to_starting'] = df.loc[valid_mask, 'pred_tanimoto_to_starting_material'].max()
        # product level
        if 'product_smi' in df.columns:
            products_with_max_tanimoto_to_starting = df.groupby('product_smi')['pred_tanimoto_to_starting_material'].max().mean()
            products_with_min_tanimoto_to_starting = df.groupby('product_smi')['pred_tanimoto_to_starting_material'].min().mean()
            metrics['products_with_max_tanimoto_to_starting'] = products_with_max_tanimoto_to_starting
            metrics['products_with_min_tanimoto_to_starting'] = products_with_min_tanimoto_to_starting
    # Tanimoto to route starting material
    if 'pred_tanimoto_to_route_starting_material' in df.columns:
        valid_mask = df['pred_tanimoto_to_route_starting_material'].notna()
        if valid_mask.sum() > 0:
            metrics['avg_tanimoto_to_route_starting'] = df.loc[valid_mask, 'pred_tanimoto_to_route_starting_material'].mean()
            metrics['max_tanimoto_to_route_starting'] = df.loc[valid_mask, 'pred_tanimoto_to_route_starting_material'].max()
        # product level
        if 'product_smi' in df.columns:
            products_with_max_tanimoto_to_route_starting = df.groupby('product_smi')['pred_tanimoto_to_route_starting_material'].max().mean()
            products_with_min_tanimoto_to_route_starting = df.groupby('product_smi')['pred_tanimoto_to_route_starting_material'].min().mean()
            metrics['products_with_max_tanimoto_to_route_starting'] = products_with_max_tanimoto_to_route_starting
            metrics['products_with_min_tanimoto_to_route_starting'] = products_with_min_tanimoto_to_route_starting
    # Tanimoto to immediate starting material
    if 'pred_tanimoto_to_immediate_starting_material' in df.columns:
        valid_mask = df['pred_tanimoto_to_immediate_starting_material'].notna()
        if valid_mask.sum() > 0:
            metrics['avg_tanimoto_to_immediate_starting'] = df.loc[valid_mask, 'pred_tanimoto_to_immediate_starting_material'].mean()
            metrics['max_tanimoto_to_immediate_starting'] = df.loc[valid_mask, 'pred_tanimoto_to_immediate_starting_material'].max()
        # product level
        if 'product_smi' in df.columns:
            products_with_max_tanimoto_to_immediate_starting = df.groupby('product_smi')['pred_tanimoto_to_immediate_starting_material'].max().mean()
            products_with_min_tanimoto_to_immediate_starting = df.groupby('product_smi')['pred_tanimoto_to_immediate_starting_material'].min().mean()
            metrics['products_with_max_tanimoto_to_immediate_starting'] = products_with_max_tanimoto_to_immediate_starting
            metrics['products_with_min_tanimoto_to_immediate_starting'] = products_with_min_tanimoto_to_immediate_starting
    if 'pred_tanimoto_to_target' in df.columns:
        valid_mask = df['pred_tanimoto_to_target'].notna()
        if valid_mask.sum() > 0:
            metrics['avg_tanimoto_to_target'] = df.loc[valid_mask, 'pred_tanimoto_to_target'].mean()
            metrics['max_tanimoto_to_target'] = df.loc[valid_mask, 'pred_tanimoto_to_target'].max()
    #Add step-level breakdown if multiple steps
    if 'reaction_step' in df.columns:
        step_counts = df['reaction_step'].value_counts().sort_index()
        for step, count in step_counts.items():
            metrics[f'samples_step_{step}'] = count
    # compute regular topk and round trip accuracy
    topk, coverage = compute_average_topk_and_coverage(df, topk_key='topk', coverage_key='round_trip_accuracy', num_products=total_products)
    metrics['avg_topk'] = topk
    metrics['avg_coverage'] = coverage
    if filter_by == 'reaction_type':
        filtered_df = df[df['pred_class'] == df['target_class']]
        topk, coverage = compute_average_topk_and_coverage(filtered_df, topk_key='topk', coverage_key='round_trip_accuracy', num_products=total_products)
        metrics['avg_topk_after_filtering'] = topk
        metrics['avg_coverage_after_filtering'] = coverage
    return metrics

def load_single_step_results(experiment_dir: str) -> pd.DataFrame:
    '''
        Load the single-step results from the experiment directory.
    '''
    # read all files
    files = [f for f in os.listdir(experiment_dir) if f.endswith('.csv') and f.startswith('eval')]
    dfs = []
    for file in files:
        df = pd.read_csv(os.path.join(experiment_dir, file))
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    if 'true_class' in df.columns and 'target_class' not in df.columns:
        df = df.rename(columns={'true_class': 'target_class'})
    return df

def load_experiment_results(
    project_root: str,
    experiment_dir: str,
    experiment_group: str,
    experiment_filters: Dict = None,
    experiment_subdir: str = ''
) -> Dict[str, Dict[int, pd.DataFrame]]:
    """
    Load all experiment results matching the given filters from the new hierarchical structure.
    Args:
        project_root: Root directory of the project
        experiment_group: Top-level experiment group (e.g., 'no_guidance', 'reaction_type_guidance')
        experiment_filters: Dict with keys like 'guidance_scale', 'min_length', 'renorm', 'time', etc.
        reaction_steps: List of reaction steps to load (if None, loads all available steps)
    Returns:
        Dict mapping experiment_params -> reaction_step -> combined DataFrame
        e.g., {'no_guidance_time123': {0: df0, 1: df1}, 'guidance0.5_length10_time456': {0: df0, 1: df1}}
    """
    experiment_dir = os.path.join(project_root, experiment_dir, experiment_group)
    if not os.path.exists(experiment_dir):
        print(f"Warning: Experiment directory {experiment_dir} does not exist")
        return {}
    # Find all experiment parameter directories
    experiment_params = []
    print(f'Loading results from {experiment_dir}')
    for f in os.listdir(experiment_dir):
        if not os.path.isdir(os.path.join(experiment_dir, f)):
            continue
        if f.endswith('_backup'):
            continue
        if experiment_filters is None:
            experiment_params.append(f)
            continue
        # Check all filter conditions
        matches = True
        for key, value in experiment_filters.items():
            if key == 'guidance_scale' and value is not None:
                if f'guidance{value}' not in f and f != 'no_guidance':
                    matches = False
            elif key == 'min_length' and value is not None:
                if f'length{value}' not in f:
                    matches = False
            elif key == 'renorm' and value is not None:
                if f'renorm{value}' not in f:
                    matches = False
            elif key == 'time_stamp' and value is not None and not value in f:
                matches = False
            elif key == 'time_regex' and value is not None:
                if not re.search(f'time{value}', f):
                    matches = False
            elif key == 'experiment_regex' and value is not None:
                if not re.search(value, f):
                    matches = False
            elif key == 'contains' and value is not None:
                if value not in f:
                    matches = False
            elif key == 'not_contains' and value is not None:
                if value in f:
                    matches = False
        if matches:
            experiment_params.append(f)
    # Load results for each experiment parameter set
    print('-'*100)
    print(f'Loading from {experiment_params}')
    for exp_params in experiment_params:
        print(f'Loading results for {exp_params}')
    print('-'*100)
    results = []
    for exp_params in experiment_params:
        exp_params_dir = os.path.join(experiment_dir, exp_params, experiment_subdir)
        df = load_single_step_results(exp_params_dir)
        df['experiment_name'] = exp_params
        results.append(df)
    return results

def merge_guided_quality_metrics(
    reaction_type_mappings_metrics: List[Dict], 
    metrics_to_exclude_from_average: List[str] = []
) -> Dict:
    '''
    Merge the guided quality metrics for the different reaction type mappings.
    '''
    merged_guided_quality_metrics = {}
    for metric in reaction_type_mappings_metrics[0].keys():
        # TODO: check if any of metrics cannot be averaged like this?
        try:
            if metric in metrics_to_exclude_from_average:
                continue
            merged_guided_quality_metrics[metric] = sum([reaction_type_mappings_metrics[i][metric] if metric in reaction_type_mappings_metrics[i] else 0 for i in range(len(reaction_type_mappings_metrics))])/len(reaction_type_mappings_metrics)
        except:
            print(f'Metric {metric} cannot be averaged')
            continue
    return merged_guided_quality_metrics

def single_step_results_with_random_reaction_types(
    experiment_info: List[Dict[str, str]],
    project_root: str,
    experiment_dir: str,
    true_routes_path: str,
    random_reaction_type_mappings: List[Dict[str, int]],
    metrics_to_exclude_from_average: List[str] = [],
    return_all_info: bool = False,
    apply_filter: bool = False,
    total_products: int = None,
    total_products_by_type: Dict[int, int] = None,
    lookahead_n: int = None,
    compute_route_results: bool = False,
) -> List[Dict]:
    """
    Aggregate manual synthesis results from multiple experiments.
    """
    # all_data: pd.DataFrame,
    # criteria: str = 'reaction_type',
    # criteria_threshold: float = 0.2,
    # lookahead_n: int = None,
    # lookahead_total_samples: int = None,
    # filter_by_class_in_lookahead: bool = True,
    # property_name: str = 'reaction_type'
    aggregates = []
    target_dfs = []
    all_guided_data = []
    for exp_idx, exp in enumerate(experiment_info):
        method_name = exp['method_name']
        experiment_group = exp['experiment_group']
        experiment_filters = {'experiment_regex': exp['experiment_regex']}
        filtering_criteria = exp['filtering_criteria']
        filtering_criteria_threshold = exp['filtering_criteria_threshold']
        select_best_experiment = exp['select_best_experiment']
        selection_method = exp['selection_method']
        selection_property_name = exp['selection_property_name']
        selection_property_threshold = exp['selection_property_threshold']
        total_samples_per_product = exp['total_samples_per_product']
        results = load_experiment_results(project_root, experiment_dir, experiment_group, experiment_filters)
        guided_data = pd.concat(results, ignore_index=True)
        reaction_type_mappings_metrics = []
        for mapping_idx, random_reaction_type_mapping in enumerate(random_reaction_type_mappings):
            guided_data['target_class'] = guided_data['product_smi'].map(random_reaction_type_mapping)
            if filtering_criteria:
                guided_data = combine_and_filter_by_criteria(
                    all_data=guided_data,
                    criteria='reaction_type',
                    criteria_threshold=filtering_criteria_threshold
                )
            if select_best_experiment:
                assert False, 'Not supported yet'
                # print(f'Selecting best experiment per product by {selection_method} with selection_property_name={selection_property_name}')
                # guided_data, _ = select_best_experiment_per_product(
                #     all_data=guided_data,
                #     selection_method=selection_method,
                #     lookahead_n=lookahead_n,
                #     lookahead_total_samples=total_samples_per_product,
                #     selection_property_name=selection_property_name,
                #     selection_property_threshold=selection_property_threshold,
                # )
            target_dfs.append(guided_data)
            all_guided_data.append(guided_data)
            #print(f'in mapping {mapping_idx} for experiment {exp_idx}')
            guided_quality_metrics = _calculate_per_experiment_metrics(
                guided_data,
                total_samples_per_product=total_samples_per_product,
                filter_by=selection_property_name,
                total_products=total_products
            )

            #print('done with metrics.')
            # per class analysis
            guided_quality_metrics = simplify_metrics(guided_quality_metrics)
            #print('before per class analsysis')
            per_class_results = per_class_analysis_manual_synthesis_results(
                guided_data,
                total_samples_per_product=total_samples_per_product,
                filter_by=selection_property_name,
                total_products_by_type=total_products_by_type
            )
            guided_quality_metrics['per_class_results'] = per_class_results
            if compute_route_results:
                with open(true_routes_path, 'r', encoding='utf-8') as f:
                    true_routes = json.load(f)
                guided_results = df_to_dict_results(guided_data)
                route_completion = calculate_route_completion_rates(
                    guided_results, true_routes, use_starting_material=False, max_steps=100
                )
                guided_quality_metrics['completion_rate'] = route_completion[
                    'mixed_param_completion'
                ]['completion_rate']
                guided_quality_metrics['method'] = method_name
                guided_quality_metrics['route_completion'] = route_completion
                guided_quality_metrics['fully_completed_routes'] = route_completion[
                    'mixed_param_completion'
                ]['fully_completed_routes']
                reaction_type_mappings_metrics.append(guided_quality_metrics)
        merged_guided_quality_metrics = merge_guided_quality_metrics(
            reaction_type_mappings_metrics,
            metrics_to_exclude_from_average
        )
        aggregates.append(merged_guided_quality_metrics)
    if return_all_info:
        return aggregates, target_dfs, all_guided_data
    else:
        return aggregates

def single_step_results(
    experiment_info: List[Dict[str, str]],
    project_root: str,
    experiment_dir: str,
    true_routes_path: str,
    return_all_info: bool = False,
    apply_filter: bool = False,
    total_products: int = None,
    all_products: List[str] = None,
    all_products_by_type: List[str] = None,
    total_products_by_type: Dict[int, int] = None,
    compute_route_results: bool = False,
) -> List[Dict]:
    """
    Aggregate manual synthesis results from multiple experiments.
    """
    # all_data: pd.DataFrame,
    # criteria: str = 'reaction_type',
    # criteria_threshold: float = 0.2,
    # lookahead_n: int = None,
    # lookahead_total_samples: int = None,
    # filter_by_class_in_lookahead: bool = True,
    # property_name: str = 'reaction_type'
    aggregates = []
    target_dfs = []
    all_guided_data = []
    for exp in experiment_info:
        method_name = exp['method_name']
        experiment_group = exp['experiment_group']
        experiment_filters = {'experiment_regex': exp['experiment_regex']}
        filtering_criteria = exp['filtering_criteria']
        filtering_criteria_threshold = exp['filtering_criteria_threshold']
        select_best_experiment = exp['select_best_experiment']
        selection_method = exp['selection_method']
        selection_property_name = exp['selection_property_name']
        selection_property_threshold = exp['selection_property_threshold']
        total_samples_per_product = exp['total_samples_per_product']
        lookahead_n = exp['lookahead_n']
        random_reaction_type_mappings = exp['random_reaction_type_mappings']
        results = load_experiment_results(project_root, experiment_dir, experiment_group, experiment_filters)
        guided_data = pd.concat(results, ignore_index=True)
        #guided_data = guided_data.drop_duplicates(subset=['product_smi', 'target_class', 'reactant_predictions'])
        if random_reaction_type_mappings:
            print(f'Mapping reaction types using {random_reaction_type_mappings}')
            guided_data['target_class'] = guided_data['target_class'].map(lambda x: random_reaction_type_mappings[str(x)])
        if filtering_criteria:
            print(f'Filtering by {filtering_criteria} with threshold {filtering_criteria_threshold}')
            guided_data = combine_and_filter_by_criteria(
                all_data=guided_data,
                criteria=filtering_criteria,
                criteria_threshold=filtering_criteria_threshold
            )
        if select_best_experiment:
            print(f'Selecting best experiment per product by {selection_method} with selection_property_name={selection_property_name}')
            guided_data, _ = select_best_experiment_per_product(
                all_data=guided_data,
                selection_method=selection_method,
                lookahead_n=lookahead_n,
                lookahead_total_samples=total_samples_per_product,
                selection_property_name=selection_property_name,
                selection_property_threshold=selection_property_threshold,
            )
        target_dfs.append(guided_data)
        all_guided_data.append(guided_data)
        guided_quality_metrics = _calculate_per_experiment_metrics(
            guided_data,
            total_samples_per_product=total_samples_per_product,
            filter_by=selection_property_name,
            total_products=total_products,
            all_products=all_products
        )
        # per class analysis
        guided_quality_metrics = simplify_metrics(guided_quality_metrics)
        print(guided_quality_metrics.keys())
        per_class_results = per_class_analysis_manual_synthesis_results(
            guided_data,
            total_samples_per_product=total_samples_per_product,
            filter_by=selection_property_name,
            total_products_by_type=total_products_by_type,
            all_products_by_type=all_products_by_type
        )
        guided_quality_metrics['per_class_results'] = per_class_results
        if compute_route_results:
            with open(true_routes_path, 'r', encoding='utf-8') as f:
                true_routes = json.load(f)
            guided_results = df_to_dict_results(guided_data)
            route_completion = calculate_route_completion_rates(
                guided_results, true_routes, use_starting_material=False, max_steps=100
            )
            guided_quality_metrics['completion_rate'] = route_completion[
                'mixed_param_completion'
            ]['completion_rate']
            guided_quality_metrics['method'] = method_name
            guided_quality_metrics['route_completion'] = route_completion
            guided_quality_metrics['fully_completed_routes'] = route_completion[
                'mixed_param_completion'
            ]['fully_completed_routes']
        aggregates.append(guided_quality_metrics)
    if return_all_info:
        return aggregates, target_dfs, all_guided_data
    else:
        return aggregates
  
def per_class_analysis_manual_synthesis_results(
    guided_data: pd.DataFrame,
    total_samples_per_product: int = 100,
    total_products_by_type: Dict[int, int] = None,
    all_products_by_type: List[str] = None,
    filter_by: str = 'topk',
) -> List[Dict]:
    """
    Per class analysis of manual synthesis results.
    """
    reaction_classes = [v for k, v in class_to_idx.items() if k != '-1']
    per_class_results = {}
    for class_idx in reaction_classes:
        class_data = guided_data[guided_data['target_class'] == class_idx]
        class_quality_metrics = _calculate_per_experiment_metrics(
            class_data,
            total_samples_per_product=total_samples_per_product,
            filter_by=filter_by,
            total_products=total_products_by_type[class_idx],
            all_products=all_products_by_type[class_idx]
        )
        class_quality_metrics = simplify_metrics(class_quality_metrics)
        per_class_results[class_idx] = class_quality_metrics
    return per_class_results

def search_results(
    experiment_info: List[Dict[str, str]],
    project_root: str,
    experiment_dir: str,
    selection_criteria: str = 'reaction_type',
    return_all_info: bool = False
) -> List[Dict]:
    """
    Aggregate search results from multiple guided experiments, selecting best per product.
    Follows the same pattern as single-step aggregation.
    
    Args:
        experiment_info: List of dicts with keys:
            - 'experiment_regex': regex pattern to match experiment directories
            - 'method_name': display name for the method
            - 'experiment_group': experiment group directory name
            - Additional optional filter keys (e.g., 'contains', 'guidance_scale', etc.)
        project_root: Root directory of the project
        experiment_dir: Base experiment directory (e.g., 'experiments/search/retro_star')
        
    Returns:
        List of dicts with aggregated metrics for each method
    """
    aggregates = []
    target_dfs = []
    all_guided_data = []
    for exp in experiment_info:
        experiment_regex = exp['experiment_regex']
        method_name = exp['method_name']
        experiment_group = exp['experiment_group']
        # Build experiment filters
        experiment_filters = {'experiment_regex': experiment_regex}
        results = load_experiment_results(
            project_root,
            experiment_dir,
            experiment_group,
            experiment_filters,
            experiment_subdir='strategy_None/evaluations'
        )
        if not results:
            print(f"Warning: No results found for {method_name}")
            continue
        # Select best experiment per product across all matching experiments
        guided_data, _ = select_search_per_product(
            list_dfs=results,
            criteria=selection_criteria
        )
        all_guided_data.append(guided_data)
        # Calculate metrics on best data
        dataset_stats, target_df = calculate_dataset_aggregates(guided_data)
        dataset_stats['method'] = method_name
        target_dfs.append(target_df)
        aggregates.append(dataset_stats)
        #print(f'dataset_stats: {dataset_stats.keys()}')
    if return_all_info:
        return aggregates, target_dfs, all_guided_data
    else:
        return aggregates

def select_search_per_product(
    list_dfs, criteria: str = 'reaction_type'
):
    '''
    Select the best search experiment per product based on the criteria.
    Args:
        list_dfs: List of dataframes containing search results
        list_experiment_names: List of experiment names corresponding to dataframes
        criteria: Criteria to select the best experiment
        
    Returns:
        best_data: DataFrame with best experiment results for each product
        best_experiments: DataFrame with metadata about which experiment was selected
    '''
    if criteria == 'reaction_type':
        return select_search_by_reaction_type(list_dfs)
    elif criteria == 'tanimoto_immediate':
        return select_search_by_tanimoto(list_dfs)
    elif criteria=='oracle':
        return select_search_by_oracle(list_dfs)
    else:
        raise ValueError(f'Criteria {criteria} not supported')

def select_search_by_reaction_type(list_dfs):
    """
    For each product, select the search experiment with best results based on hierarchical criteria:
    4. Route with max number of exact rxn type matches
    5. Total number of exact rxn type matches across all routes
    6. A route was found (solved == True)
    
    Args:
        list_dfs: List of dataframes containing search results
        list_experiment_names: List of experiment names corresponding to dataframes
        
    Returns:
        best_data: DataFrame with best experiment results for each product
        best_experiments: DataFrame with metadata about which experiment was selected
    """
    # Combine all dataframes
    all_data = pd.concat(list_dfs, ignore_index=True)
    # Compute metrics per product per experiment
    def compute_metrics(group):
        # Criterion 4: Maximum number of exact rxn type matches in a single route
        if 'pred_class' in group.columns and 'target_class' in group.columns and 'sample_route_idx' in group.columns:
            # For each route, count how many reactions have matching types
            route_match_counts = group.groupby('sample_route_idx').apply(
                lambda x: (x['pred_class'] == x['target_class']).sum(),
                include_groups=False
            )
            # Take the maximum across all routes
            max_rxn_type_matches_per_route = route_match_counts.max() if len(route_match_counts) > 0 else 0
        else:
            max_rxn_type_matches_per_route = 0
        # Criterion 5: Total number of exact rxn type matches across all routes
        if 'pred_class' in group.columns and 'target_class' in group.columns:
            num_exact_class_matches = (group['pred_class'] == group['target_class']).sum()
        else:
            num_exact_class_matches = 0
        # Criterion 6: Route was found
        route_found = group['solved'].any() if 'solved' in group.columns else False
        return pd.Series({
            'max_rxn_type_matches_per_route': max_rxn_type_matches_per_route,
            'num_exact_class_matches': num_exact_class_matches,
            'route_found': route_found
        })
    # Group by product and experiment, compute metrics
    metrics = all_data.groupby(
        ['target_idx', 'experiment_name'],
        as_index=False
    ).apply(compute_metrics, include_groups=False)
    # Sort by criteria in order of preference
    # For boolean columns, convert to int so True > False
    metrics_sorted = metrics.sort_values(
        by=[
            'target_idx',
            'max_rxn_type_matches_per_route',
            'num_exact_class_matches',
            'route_found'
        ],
        ascending=[True, False, False, False]
    )
    # Take best experiment per product
    best_experiments = metrics_sorted.groupby('target_idx').first().reset_index()
    # Join back to get full data for best experiments
    best_data = all_data.merge(
        best_experiments[['target_idx', 'experiment_name']],
        on=['target_idx', 'experiment_name']
    )
    return best_data, best_experiments

def select_search_by_oracle(list_dfs):
    """
    For each product, select the search experiment with best results based on hierarchical criteria:
    1. Exact route was found (product_matches == True)
    2. Route with max number of topk matches
    3. Total number of topk matches across all routes
    4. Route with max number of exact rxn type matches
    5. Total number of exact rxn type matches across all routes
    6. A route was found (solved == True)
    
    Args:
        list_dfs: List of dataframes containing search results
        list_experiment_names: List of experiment names corresponding to dataframes
        
    Returns:
        best_data: DataFrame with best experiment results for each product
        best_experiments: DataFrame with metadata about which experiment was selected
    """
    # Combine all dataframes
    all_data = pd.concat(list_dfs, ignore_index=True)
    # Compute metrics per product per experiment
    def compute_metrics(group):
        # Criterion 1: Exact route found (all reactions in at least one route have topk=True)
        if 'topk' in group.columns and 'sample_route_idx' in group.columns:
            # Check if any route has all topk=True
            has_exact_route = group.groupby('sample_route_idx')['topk'].all().any()
        else:
            has_exact_route = False
        # Criterion 2: Maximum number of topk matches in a single route
        if 'topk' in group.columns and 'sample_route_idx' in group.columns:
            # For each route, count how many reactions have topk=True
            route_topk_counts = group.groupby('sample_route_idx')['topk'].sum()
            # Take the maximum across all routes
            max_topk_matches_per_route = route_topk_counts.max() if len(route_topk_counts) > 0 else 0
        else:
            max_topk_matches_per_route = 0
        # Criterion 3: Total number of topk matches across all routes
        num_topk_matches = group['topk'].sum() if 'topk' in group.columns else 0
        # Criterion 4: Maximum number of exact rxn type matches in a single route
        if 'pred_class' in group.columns and 'target_class' in group.columns and 'sample_route_idx' in group.columns:
            # For each route, count how many reactions have matching types
            route_match_counts = group.groupby('sample_route_idx').apply(
                lambda x: (x['pred_class'] == x['target_class']).sum(),
                include_groups=False
            )
            # Take the maximum across all routes
            max_rxn_type_matches_per_route = route_match_counts.max() if len(route_match_counts) > 0 else 0
        else:
            max_rxn_type_matches_per_route = 0
        # Criterion 5: Total number of exact rxn type matches across all routes
        if 'pred_class' in group.columns and 'target_class' in group.columns:
            num_exact_class_matches = (group['pred_class'] == group['target_class']).sum()
        else:
            num_exact_class_matches = 0
        # Criterion 6: Route was found
        route_found = group['solved'].any() if 'solved' in group.columns else False
        return pd.Series({
            'has_exact_route': has_exact_route,
            'max_topk_matches_per_route': max_topk_matches_per_route,
            'num_topk_matches': num_topk_matches,
            'max_rxn_type_matches_per_route': max_rxn_type_matches_per_route,
            'num_exact_class_matches': num_exact_class_matches,
            'route_found': route_found
        })
    # Group by product and experiment, compute metrics
    metrics = all_data.groupby(
        ['target_idx', 'experiment_name'],
        as_index=False
    ).apply(compute_metrics, include_groups=False)
    # Sort by criteria in order of preference
    # For boolean columns, convert to int so True > False
    metrics_sorted = metrics.sort_values(
        by=[
            'target_idx',
            'has_exact_route',
            'max_topk_matches_per_route',
            'num_topk_matches',
            'max_rxn_type_matches_per_route',
            'num_exact_class_matches',
            'route_found'
        ],
        ascending=[True, False, False, False, False, False, False]
    )
    # Take best experiment per product
    best_experiments = metrics_sorted.groupby('target_idx').first().reset_index()
    # Join back to get full data for best experiments
    best_data = all_data.merge(
        best_experiments[['target_idx', 'experiment_name']],
        on=['target_idx', 'experiment_name']
    )
    return best_data, best_experiments

def select_search_by_tanimoto(list_dfs):
    """
    For each product, select the search experiment with best results based on hierarchical criteria:
    1. Route contains starting material
    2. Exact route was found (product_matches == True)
    3. Route with max number of topk matches
    4. Total number of topk matches across all routes
    5. Route with highest avg tanimoto similarity
    6. A route was found (solved == True)
    
    Args:
        list_dfs: List of dataframes containing search results
        list_experiment_names: List of experiment names corresponding to dataframes
        
    Returns:
        best_data: DataFrame with best experiment results for each product
        best_experiments: DataFrame with metadata about which experiment was selected
    """
    all_data = pd.concat(list_dfs, ignore_index=True)
    # Compute metrics per product per experiment
    def compute_metrics(group):
        # Criterion 1: Route contains starting material
        if 'original_starting_material' in group.columns and 'reactant_predictions' in group.columns and 'sample_route_idx' in group.columns:
            route_contains_sm = group.groupby('sample_route_idx').apply(
                lambda route_group: route_group.apply(
                    lambda row: (
                        row['original_starting_material'] in row['reactant_predictions'].split('.')
                        if pd.notna(row['original_starting_material']) and pd.notna(row['reactant_predictions'])
                        else False
                    ),
                    axis=1
                ).any(),  # True if ANY row in the route has the SM
                include_groups=False
            ).any()  # True if ANY route contains the SM
        else:
            route_contains_sm = False
        # Criterion 2: Exact route found (all reactions in at least one route have topk=True)
        if 'topk' in group.columns and 'sample_route_idx' in group.columns:
            has_exact_route = group.groupby('sample_route_idx')['topk'].all().any()
        else:
            has_exact_route = False
        # Criterion 3: Maximum number of topk matches in a single route
        if 'topk' in group.columns and 'sample_route_idx' in group.columns:
            route_topk_counts = group.groupby('sample_route_idx')['topk'].sum()
            max_topk_matches_per_route = route_topk_counts.max() if len(route_topk_counts) > 0 else 0
        else:
            max_topk_matches_per_route = 0
        # Criterion 4: Total number of topk matches across all routes
        num_topk_matches = group['topk'].sum() if 'topk' in group.columns else 0
        # Criterion 5: Route with highest avg tanimoto similarity
        if 'pred_tanimoto_to_target' in group.columns and 'sample_route_idx' in group.columns:
            # For each route, compute average tanimoto
            route_avg_tanimoto = group.groupby('sample_route_idx')['pred_tanimoto_to_target'].mean()
            # Take the maximum average across all routes
            max_avg_tanimoto = route_avg_tanimoto.max() if len(route_avg_tanimoto) > 0 else 0
        else:
            max_avg_tanimoto = 0
        # Criterion 6: Route was found
        route_found = group['solved'].any() if 'solved' in group.columns else False
        return pd.Series({
            'route_contains_sm': route_contains_sm,
            'has_exact_route': has_exact_route,
            'max_topk_matches_per_route': max_topk_matches_per_route,
            'num_topk_matches': num_topk_matches,
            'max_avg_tanimoto': max_avg_tanimoto,
            'route_found': route_found
        })
    # Group by product and experiment, compute metrics
    metrics = all_data.groupby(
        ['target_idx', 'experiment_name'], 
        as_index=False
    ).apply(compute_metrics, include_groups=False)
    # Sort by criteria in order of preference
    metrics_sorted = metrics.sort_values(
        by=[
            'target_idx',
            'route_contains_sm',
            'has_exact_route',
            'max_topk_matches_per_route',
            'num_topk_matches',
            'max_avg_tanimoto',
            'route_found'
        ],
        ascending=[True, False, False, False, False, False, False]
    )
    # Take best experiment per product
    best_experiments = metrics_sorted.groupby('target_idx').first().reset_index()
    # Join back to get full data for best experiments
    best_data = all_data.merge(
        best_experiments[['target_idx', 'experiment_name']], 
        on=['target_idx', 'experiment_name']
    )
    return best_data, best_experiments

def calculate_per_target_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate metrics for each target, including unsolved targets as zeros"""
    target_metrics = []
    # Process solved targets
    for target_idx, target_group in df.groupby('target_idx'):
        true_length = target_group['true_route_length'].iloc[0]
        metrics = {
            'target_idx': target_idx,
            'original_target': target_group['original_target'].iloc[0],
            'original_starting_material': target_group['original_starting_material'].iloc[0],
            'true_route_length': true_length,
            'solved': target_group['solved'].iloc[0],
            'num_routes': target_group['sample_route_idx'].nunique(),
            'num_nonoverlapping_routes': target_group['num_unique_routes'].iloc[0],
            # Search metrics
            'avg_nodes_explored': target_group['num_nodes_explored'].mean(), # need the info for the unsolved ones
            'avg_model_calls': target_group['num_model_calls'].mean(),
            'avg_time_taken': target_group['time_taken'].mean(),
            'avg_search_iterations': target_group['num_search_iterations'].mean(),
            # Route length
            'avg_route_length': target_group.groupby('sample_route_idx').size().mean(),
            'route_length_diff': abs(target_group.groupby('sample_route_idx').size().mean() - true_length),
            'route_length_ratio': target_group.groupby('sample_route_idx').size().mean() / true_length if true_length > 0 else np.nan,
            'has_exact_length_match': (target_group.groupby('sample_route_idx').size() == true_length).any(),
            # Reaction quality
            'avg_exact_match': target_group['topk'].mean(),
            'avg_round_trip': target_group['round_trip_accuracy'].mean(),
            'avg_rxn_type_match': (target_group['pred_class'] == target_group['target_class']).mean(),
            'avg_tanimoto_to_target': target_group['pred_tanimoto_to_target'].mean(),
            'avg_tanimoto_to_sm': target_group['pred_tanimoto_to_starting_material'].mean(),
            'avg_classifier_confidence': target_group['classifier_confidence'].mean(),
            'avg_rxn_name_match': (target_group['rxn_insight_NAME']!='OtherReaction').mean(),
            # Perfect routes
            'has_perfect_exact_match_route': target_group.groupby('sample_route_idx')['topk'].all().any(),
            'has_perfect_round_trip_route': target_group.groupby('sample_route_idx')['round_trip_accuracy'].all().any(),
            'has_perfect_rxn_name_match_route': target_group.groupby('sample_route_idx').apply(
                lambda x: (x['rxn_insight_NAME']!='OtherReaction').all(),
                include_groups=False
            ).any(),
            'num_perfect_exact_match_routes': target_group.groupby('sample_route_idx')['topk'].all().sum(),
            'num_perfect_round_trip_routes': target_group.groupby('sample_route_idx')['round_trip_accuracy'].all().sum(),
            # sm steering metrics
            'solve_rate_with_sm': target_group.groupby(['sample_route_idx']).apply(
                                                lambda group: group.apply(
                                                    lambda row: (
                                                        row['original_starting_material'] in row['reactant_predictions'].split('.')
                                                        if pd.notna(row['original_starting_material']) and pd.notna(row['reactant_predictions'])
                                                        else False
                                                    ),
                                                    axis=1
                                                ).any()  # True if ANY row in the route has the SM
                                            ).any(),
            'num_routes_with_sm': target_group.groupby(['sample_route_idx']).apply(
                                                lambda group: group.apply(
                                                    lambda row: (
                                                        row['original_starting_material'] in row['reactant_predictions'].split('.')
                                                        if pd.notna(row['original_starting_material']) and pd.notna(row['reactant_predictions'])
                                                        else False
                                                    ),
                                                    axis=1
                                                ).any()  # True if ANY row in the route has the SM
                                            ).mean(),
            # computing the number of unique routes requires finding nonoverlapping routes, too much work for now
        }
        target_metrics.append(metrics)
    
    return pd.DataFrame(target_metrics).sort_values('target_idx')

def calculate_dataset_aggregates(df: pd.DataFrame) -> Dict[str, float]:
    """Calculate dataset-level aggregates including all targets"""
    df = df.fillna({'true_reactants': 'N'})
    df = df.fillna({'true_product_cano': 'Br'})
    df = df.fillna({'true_reaction_cano': 'N>>Br'})
    target_df = calculate_per_target_metrics(df)
    total_targets = len(target_df)
    solved_targets = target_df['solved'].sum()
    solved_targets_indices = target_df[target_df['solved'] == 1]['target_idx'].tolist()
    solved_with_sm_indices = target_df[target_df['solve_rate_with_sm'] == 1]['target_idx'].tolist()

    metrics = {
        # Basic counts
        'total_targets': total_targets,
        'solved_targets': solved_targets,
        'solve_rate': solved_targets / total_targets,
        'solve_rate_with_sm': target_df['solve_rate_with_sm'].mean(),
        'solved_targets_indices': solved_targets_indices,
        'solved_with_sm_indices': solved_with_sm_indices,
        # Search metrics (averaged over ALL targets)
        'avg_nodes_explored': target_df['avg_nodes_explored'].mean(),
        'avg_model_calls': target_df['avg_model_calls'].mean(),
        'avg_time_taken': target_df['avg_time_taken'].mean(),
        'avg_routes_per_target': target_df['num_routes'].mean(),
        'avg_num_nonoverlapping_routes': target_df['num_nonoverlapping_routes'].mean(),
        # Dataset-level quality (total correct / total reactions)
        'dataset_avg_exact_match': df['topk'].sum() / len(df),
        'dataset_avg_round_trip': df['round_trip_accuracy'].sum() / len(df),
        'dataset_avg_rxn_type_match': (df['pred_class'] == df['target_class']).sum() / len(df),
        'dataset_avg_tanimoto_to_target': df['pred_tanimoto_to_target'].mean(),
        'dataset_avg_tanimoto_to_sm': df['pred_tanimoto_to_starting_material'].mean(),
        'dataset_avg_rxn_name_match': (df['rxn_insight_NAME']!='OtherReaction').sum() / len(df),
        # Per-target average quality (mean across ALL targets)
        'target_avg_exact_match': target_df['avg_exact_match'].mean(),
        'target_avg_round_trip': target_df['avg_round_trip'].mean(),
        'target_avg_rxn_type_match': target_df['avg_rxn_type_match'].mean(),
        'target_avg_tanimoto_to_target': target_df['avg_tanimoto_to_target'].mean(),
        'target_avg_tanimoto_to_sm': target_df['avg_tanimoto_to_sm'].mean(),
        'target_avg_rxn_name_match': target_df['avg_rxn_name_match'].mean(),
        'target_avg_contains_starting_material': target_df['solve_rate_with_sm'].mean(),
        'num_routes_with_sm': target_df['num_routes_with_sm'].mean(),
        # Perfect route metrics
        'avg_targets_with_exact_match_route': target_df['has_perfect_exact_match_route'].mean(),
        'avg_targets_with_round_trip_route': target_df['has_perfect_round_trip_route'].mean(),
        'avg_targets_with_rxn_name_match_route': target_df['has_perfect_rxn_name_match_route'].mean(),
        # Route length
        'avg_predicted_route_length': target_df[target_df['solved'] == 1]['avg_route_length'].mean(),
        'avg_true_route_length': target_df[target_df['solved'] == 1]['true_route_length'].mean(),
        'avg_route_length_diff': target_df[target_df['solved'] == 1]['route_length_diff'].mean(),
        'avg_targets_with_exact_length_match': target_df['has_exact_length_match'].mean(),
    }
    return metrics, target_df

def combine_and_filter_by_criteria(
    all_data: pd.DataFrame, 
    criteria: str = 'reaction_type',
    criteria_threshold: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each product, select the experiment with best results based on tanimoto similarity to the target.
    """
    if criteria == 'reaction_type':
        print('filtering by reaction type')
        all_data = all_data[(all_data['pred_class'] == all_data['target_class'])]
    elif criteria == 'tanimoto_route':
        print(f'filtering by tanimoto similarity to route starting material with threshold {criteria_threshold}')
        all_data = all_data[all_data['pred_tanimoto_to_route_starting_material'] > criteria_threshold]
    elif criteria == 'tanimoto_immediate':
        print(f'filtering by tanimoto similarity to immediate starting material with threshold {criteria_threshold}')
        all_data = all_data[all_data['pred_tanimoto_to_immediate_starting_material'] > criteria_threshold]
    elif criteria == 'random_reaction_type':
        print('filtering by random reaction type')
        all_data = all_data[(all_data['random_reaction_type'] == all_data['target_class'])]
    else:
        raise ValueError(f'Criteria {criteria} not supported')
    return all_data

def select_best_experiment_per_product(
    all_data: pd.DataFrame, 
    selection_method: str = 'reaction_type',
    lookahead_n: int = None,
    lookahead_total_samples: int = None,
    selection_property_name: str = 'reaction_type',
    selection_property_threshold: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if selection_method == 'reaction_type':
        return select_by_reaction_type(all_data)
    elif selection_method == 'tanimoto_immediate':
        return select_by_tanimoto(all_data)
    elif selection_method == 'oracle':
        return select_by_oracle(all_data)
    elif selection_method == 'lookahead':
        print(f'looking ahead with {lookahead_n} samples per product and {lookahead_total_samples} total samples')
        return select_by_lookahead(
            all_data=all_data,
            n_lookahead=lookahead_n, 
            lookahead_total_samples=lookahead_total_samples,
            selection_property_threshold=selection_property_threshold,
            selection_property_name=selection_property_name
        )
    else:
        raise ValueError(f'Selection method {selection_method} not supported')

def select_by_tanimoto(
    list_dfs: List[pd.DataFrame]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each product, select the experiment with best results based on tanimoto similarity to the target.
    """
    all_data = pd.concat(list_dfs, ignore_index=True)
    # Compute metrics per product per experiment
    def compute_metrics(group):
        # Find rank of exact match using topk column
        # Average samples meeting ground truth class
        avg_tanimoto_to_starting_material = (group['pred_tanimoto_to_starting_material']).mean()
        # Average samples with round trip matches
        avg_round_trip = group['round_trip_accuracy'].mean()
        # Average samples with identified rxn name
        avg_has_name = (group['rxn_insight_NAME']!='OtherReaction').mean()
        return pd.Series({
            'avg_tanimoto_to_starting_material': avg_tanimoto_to_starting_material,
            'avg_round_trip': avg_round_trip,
            'avg_has_name': avg_has_name
        })
    # Group by product and experiment, compute metrics
    metrics = all_data.groupby(['product_smi', 'experiment_name'], as_index=False).apply(compute_metrics, include_groups=False)
    # Sort by criteria
    metrics_sorted = metrics.sort_values(
        by=['product_smi', 'avg_tanimoto_to_starting_material', 'avg_round_trip', 'avg_has_name'],
        ascending=[True, False, False, False] # [True, True, False, False, False]
    )
    # Take best experiment per product
    best_experiments = metrics_sorted.groupby('product_smi').first().reset_index()
    # Join back to get full data for best experiments
    best_data = all_data.merge(
        best_experiments[['product_smi', 'experiment_name']], 
        on=['product_smi', 'experiment_name']
    )
    return best_data, best_experiments

def select_by_reaction_type(
    list_dfs: List[pd.DataFrame]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each product, select the experiment with best results based on tanimoto similarity to the target.
    """
    all_data = pd.concat(list_dfs, ignore_index=True)
    # Compute metrics per product per experiment
    def compute_metrics(group):
        # Average samples meeting ground truth class
        avg_correct_class = (group['pred_class'] == group['target_class']).mean()
        # Average samples with round trip matches
        avg_round_trip = group['round_trip_accuracy'].mean()
        # Average samples with identified rxn name
        avg_has_name = (group['rxn_insight_NAME']!='OtherReaction').mean()
        return pd.Series({
            'avg_correct_class': avg_correct_class,
            'avg_round_trip': avg_round_trip,
            'avg_has_name': avg_has_name
        })
    # Group by product and experiment, compute metrics
    metrics = all_data.groupby(['product_smi', 'experiment_name'], as_index=False).apply(compute_metrics, include_groups=False)
    # Sort by criteria
    metrics_sorted = metrics.sort_values(
        #by=['product_smi', 'exact_match_rank', 'avg_correct_class', 'avg_round_trip', 'avg_has_name'],
        by=['product_smi', 'avg_correct_class', 'avg_round_trip', 'avg_has_name'],
        ascending=[True, False, False, False] # [True, True, False, False, False]
    )
    # Take best experiment per product
    best_experiments = metrics_sorted.groupby('product_smi').first().reset_index()  
    # Join back to get full data for best experiments
    best_data = all_data.merge(
        best_experiments[['product_smi', 'experiment_name']], 
        on=['product_smi', 'experiment_name']
    )
    return best_data, best_experiments

def select_by_oracle(
    all_data: List[pd.DataFrame]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each product, select the experiment with best results based on hierarchical criteria.
    """
    # Compute metrics per product per experiment
    def compute_metrics(group):
        # Find rank of exact match using topk column
        exact_match_mask = group['topk'] == True
        if exact_match_mask.any():
            # First True occurrence is highest rank (1-indexed)
            exact_match_rank = exact_match_mask.idxmax() - group.index[0] + 1
        else:
            exact_match_rank = float('inf')  # No match gets worst rank
        # Average samples meeting ground truth class
        avg_correct_class = (group['pred_class'] == group['target_class']).mean()
        # Average samples with round trip matches
        avg_round_trip = group['round_trip_accuracy'].mean()
        # Average samples with identified rxn name
        avg_has_name = (group['rxn_insight_NAME']!='OtherReaction').mean()
        return pd.Series({
            'exact_match_rank': exact_match_rank,
            'avg_correct_class': avg_correct_class,
            'avg_round_trip': avg_round_trip,
            'avg_has_name': avg_has_name
        })
    # Group by product and experiment, compute metrics
    metrics = all_data.groupby(['product_smi', 'experiment_name'], as_index=False).apply(compute_metrics, include_groups=False)
    # Sort by criteria
    metrics_sorted = metrics.sort_values(
        by=['product_smi', 'exact_match_rank', 'avg_correct_class', 'avg_round_trip', 'avg_has_name'],
        ascending=[True, True, False, False, False] # [True, True, False, False, False]
    )
    # Take best experiment per product
    best_experiments = metrics_sorted.groupby('product_smi').first().reset_index()
    # Join back to get full data for best experiments
    best_data = all_data.merge(
        best_experiments[['product_smi', 'experiment_name']], 
        on=['product_smi', 'experiment_name']
    )
    return best_data, best_experiments

def score_and_rank_predictions_like_rsmiles(
    samples_list: list[pd.DataFrame],
    experiment_names: list[str],
    prediction_col: str = 'reactant_predictions',
    # Experiment weighting options
    experiment_weights: Optional[dict[str, float]] = None,
    use_rta_weights: bool = False,
    rta_col: str = 'round_trip_accuracy',
    # Rank weighting options
    rank_alpha: float = 3.0,
    # Output options
    return_details: bool = False,
) -> pd.DataFrame:
    """
    Score and rank predictions from multiple experiments using a flexible weighting scheme inspired from RSmiles.
    
    Score formula:
        score(r) = sum_over_experiments(w_exp * sum_over_ranks(indicator[r at rank k] * rank_weight(k)))
    
    Parameters
    ----------
    samples_list : list[pd.DataFrame]
        List of DataFrames, one per experiment, containing predictions.
        Each DataFrame should have predictions ranked by row order (best first)
        or have an explicit rank column.
    experiment_names : list[str]
        Names of experiments corresponding to each DataFrame in samples_list.
    prediction_col : str
        Column name containing the predicted reactants (e.g., SMILES strings).
    rank_col : Optional[str]
        Column containing explicit ranks. If None, uses row order (0-indexed).
    
    experiment_weights : Optional[dict[str, float]]
        Manual weights for each experiment. If None and use_rta_weights=False,
        all experiments weighted equally (=1.0).
    use_rta_weights : bool
        If True, compute experiment weights from mean round-trip accuracy.
        Overrides experiment_weights if both provided.
    rta_col : str
        Column name for round-trip accuracy (used if use_rta_weights=True).
    
    rank_weighting : str
        How to weight predictions by their rank:
        - 'none': All ranks weighted equally (=1.0)
        - 'reciprocal': 1/k (strong preference for top ranks)
        - 'log': 1/log(k+1) (gentler decay)
        - 'linear': (k_max - k + 1) / k_max (linear decay)
        - 'convex': 1/k^strength (adjustable via rank_decay_strength)
    rank_decay_strength : float
        Exponent for 'convex' rank weighting. Higher = stronger decay.
        Also scales 'log' weighting: 1/log(k+1)^strength
    
    return_details : bool
        If True, include columns showing contribution from each experiment.
    
    Returns
    -------
    pd.DataFrame
        Deduplicated predictions with columns:
        - prediction_col: The predicted reactants
        - 'score': Aggregated score
        - 'total_occurrences': Number of times this prediction appeared
        - 'experiments': List of experiments that produced this prediction
        - 'best_rank': Best (lowest) rank achieved across experiments
        - Additional detail columns if return_details=True
        Sorted by score (descending).
    
    Examples
    --------
    """
    if len(samples_list) != len(experiment_names):
        raise ValueError("samples_list and experiment_names must have same length")
    # --- Determine experiment weights ---
    if use_rta_weights:
        exp_weights = {}
        for df, exp_name in zip(samples_list, experiment_names):
            if rta_col not in df.columns:
                raise ValueError(f"RTA column '{rta_col}' not found in data for experiment '{exp_name}'")
            exp_weights[exp_name] = df[rta_col].mean()
    elif experiment_weights is not None:
        exp_weights = experiment_weights.copy()
        # Fill missing experiments with 1.0
        for exp_name in experiment_names:
            if exp_name not in exp_weights:
                exp_weights[exp_name] = 1.0
    else:
        exp_weights = {exp_name: 1.0 for exp_name in experiment_names}
    # --- Aggregate scores across all experiments ---
    prediction_data = defaultdict(lambda: {
        'total_score': 0.0,
        'occurrences': 0,
        'experiments': [],
        'ranks': [],
        'exp_contributions': defaultdict(float),
    })
    # obtain list of predictions
    all_predictions = list(set(p for df in samples_list for p in df[prediction_col].unique()))
    global_k_max = max(len(df) for df in samples_list)
    for prediction_idx, prediction in enumerate(all_predictions):
        for df, exp_name in zip(samples_list, experiment_names):
            prediction_df = df[df[prediction_col] == prediction] # add other identifiers
            if prediction_df.empty:
                continue
            if len(prediction_df) > 1:
                raise ValueError(f"Duplicate prediction '{prediction}' in experiment '{exp_name}'")
            k = prediction_df.index.item()
            score = 1/(1+rank_alpha*k) # normally k-1 but here it's 0-indexed
            w_exp = exp_weights[exp_name]
            exp_weighted_score = w_exp * score
            # Aggregate
            prediction_data[prediction]['total_score'] += exp_weighted_score
            prediction_data[prediction]['occurrences'] += 1
            prediction_data[prediction]['experiments'].append(exp_name)
            prediction_data[prediction]['ranks'].append(k)
            prediction_data[prediction]['exp_contributions'][exp_name] = exp_weighted_score
        #print('-'*100)
    # --- Build output DataFrame ---
    results = []
    for prediction, data in prediction_data.items():
        row = {
            prediction_col: prediction,
            'score': data['total_score'],
            'total_occurrences': data['occurrences'],
            'experiments': list(set(data['experiments'])),
            'n_experiments': len(set(data['experiments'])),
            'best_rank': min(data['ranks']),
            'all_ranks': data['ranks'],
        }
        if return_details:
            for exp_name in experiment_names:
                row[f'contrib_{exp_name}'] = data['exp_contributions'].get(exp_name, 0.0)
        results.append(row)
    result_df = pd.DataFrame(results)
    if result_df.empty:
        return result_df
    # Sort by score descending, then by best_rank ascending (as tiebreaker)
    result_df = result_df.sort_values(
        by=['score', 'best_rank'],
        ascending=[False, True]
    ).reset_index(drop=True)
    # Add final rank
    result_df['final_rank'] = result_df.index + 1
    return result_df

def select_by_lookahead(
    all_data: pd.DataFrame,
    n_lookahead: int = 10,
    lookahead_total_samples: int = 100,
    selection_property_name: str = 'reaction_type',
    selection_property_threshold: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each product, select samples using lookahead logic:
    - Take top n samples from each experiment
    - Choose best experiment based on earliest rank meeting criteria
    - Fill remaining slots with best experiment per product
    """
    # Get unique products and experiments
    # products = all_data['product_smi'].unique()
    # NOTE: using this because sometimes I augment the dataset with multiple product reaction type pairs
    # to try different guidance targets at once
    product_reaction_pairs = all_data.groupby(['product_smi', 'target_class']).size().index.values
    experiments = all_data['experiment_name'].unique()
    selected_samples = []
    best_exp_per_product = {}
    kept_products = []
    print(f'looking ahead with {n_lookahead} samples per product and {lookahead_total_samples} total samples')
    for product, target_class in product_reaction_pairs:
        product_data = all_data[(all_data['product_smi']==product) & (all_data['target_class']==target_class)]
        # assert product_data.groupby('experiment_name')['reactant_predictions'].apply(
        #     lambda x: x.is_unique
        # ).all(), f"Duplicate predictions within an experiment for product {product}, target {target_class}"
        # Step 1: Take top n from each experiment
        selected_experiments_per_product = []
        lookahead_samples = []
        budget = lookahead_total_samples
        samples_per_experiment = {}
        for exp in experiments:
            if budget <= 0:
                # we run out of lookahead budget
                print(
                    f"Lookahead budget exhausted for {product}: "
                    f"skipped {len(experiments) - len(selected_experiments_per_product)}/{len(experiments)} experiments"
                )
                break
            # reset the index of the product and exp dataframe,
            # because using the index as the rank of the predictions in a single experiment per one product
            exp_data = product_data[product_data['experiment_name']==exp].reset_index(drop=True)
            top_n = exp_data.head(n_lookahead)
            lookahead_samples.append(top_n)
            budget -= n_lookahead
            selected_experiments_per_product.append(exp)
            samples_per_experiment[exp] = [top_n]
        lookahead_df = pd.concat(lookahead_samples, ignore_index=False)
        # Step 2: Compute metrics on lookahead samples per experiment
        def compute_metrics(group):
            if selection_property_name == 'reaction_type':
                avg_class_accuracy = (group['pred_class']==group['target_class']).mean()
                avg_round_trip = group['round_trip_accuracy'].mean()
                avg_has_name = (group['rxn_insight_NAME']!='OtherReaction').mean()
                return pd.Series({
                    'avg_class_accuracy': avg_class_accuracy,
                    'avg_round_trip': avg_round_trip,
                    'avg_has_name': avg_has_name
                })
            elif selection_property_name == 'tanimoto_immediate':
                earliest_threshold_rank = group[
                    'pred_tanimoto_to_starting_material'
                ].idxmax()-group.index[0]+1
                avg_tanimoto = group['pred_tanimoto_to_starting_material'].mean()
                avg_round_trip = group['round_trip_accuracy'].mean()
                avg_has_name = (group['rxn_insight_NAME'] != 'OtherReaction').mean()
                return pd.Series({
                    'earliest_threshold_rank': earliest_threshold_rank,
                    'avg_tanimoto_to_starting_material': avg_tanimoto,
                    'avg_round_trip': avg_round_trip,
                    'avg_has_name': avg_has_name
                })
            else:
                raise ValueError(f'Property {selection_property_name} not supported')
        lookahead_metrics = lookahead_df.groupby('experiment_name', as_index=False).apply(
            compute_metrics, include_groups=False
        )
        # Sort to find best experiment (first metric highest, then tie-breakers)
        sort_cols = list(lookahead_metrics.columns.values[1:])
        if selection_property_name == 'reaction_type':
            sort_ascending = [False] * len(sort_cols)
        elif selection_property_name == 'tanimoto_immediate':
            # earliest_threshold_rank: lower is better (ascending=True)
            # avg_tanimoto, avg_round_trip, avg_has_name: higher is better
            sort_ascending = [True, False, False, False]
        else:
            raise ValueError(f"Don't know the lookahead metric sorting order for {selection_property_name}")
        lookahead_metrics_sorted = lookahead_metrics.sort_values(
            by=sort_cols,
            ascending=sort_ascending
        )
        if len(lookahead_metrics_sorted) == 0:
            print(f'no samples found for product {product}')
            continue
        best_experiment = lookahead_metrics_sorted.iloc[0]['experiment_name']
        best_exp_per_product[product] = best_experiment
        kept_products.append(product)
        ## add lookahead results and remaining budget samples from best experiment
        selected_samples_per_product = [lookahead_df]
        best_exp_data = product_data[product_data['experiment_name']==best_experiment].reset_index(drop=True)
        if budget > 0:
            print(f'adding budget={budget} remaining samples from experiment: {best_experiment}')
            # take the highest ranked remaining (of size budget) samples from the best experiment
            best_exp_remaining = best_exp_data.iloc[n_lookahead:n_lookahead+budget]
            selected_samples_per_product.append(best_exp_remaining)
            samples_per_experiment[best_experiment].append(best_exp_remaining)
        selected_samples_df = pd.concat(selected_samples_per_product, ignore_index=False)
        samples_per_experiment = {
            k: pd.concat(v, ignore_index=False)
            for k, v in samples_per_experiment.items()
        }
        experiment_weights = {
                exp: (2.0 if exp == best_experiment else 1.0)
                for exp in experiments
        }
        # add ranking logic per product
        ranking_result_df = score_and_rank_predictions_like_rsmiles(
            samples_list=list(samples_per_experiment.values()),
            experiment_names=list(samples_per_experiment.keys()),
            experiment_weights=experiment_weights,
            prediction_col='reactant_predictions'
        )
        ranked_df_n = len(ranking_result_df)
        ranked_df = ranking_result_df.merge(
            selected_samples_df.drop_duplicates(
                subset=['product_smi', 'target_class', 'true_reactants', 'reactant_predictions']
            ),
            on=['reactant_predictions'], how='inner'
        )
        assert len(ranked_df) == ranked_df_n, \
            f"Merging ranked dataframe lead to a different number of rows: len(ranked_df)!=ranked_df_n: {len(ranked_df)}!={ranked_df_n}."
        ranked_df = ranked_df[ranked_df['pred_class'] == ranked_df['target_class']]
        if budget > 0:
            ranked_df['best_experiment'] = best_experiment
        selected_samples.append(ranked_df)
    output_df = pd.concat(selected_samples, ignore_index=True)
    # Create summary
    best_experiments_summary = pd.DataFrame({
        'product_smi': kept_products,
        'best_experiment': [best_exp_per_product[p] for p in kept_products]
    })
    return output_df, best_experiments_summary

def select_by_lookahead_old(
    all_data: pd.DataFrame,
    n_lookahead: int = 10,
    lookahead_total_samples: int = 100,
    selection_property_name: str = 'reaction_type',
    selection_property_threshold: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each product, select samples using lookahead logic:
    - Take top n samples from each experiment
    - Choose best experiment based on earliest rank meeting criteria
    - Fill remaining slots with best experiment per product
    """
    # Get unique products and experiments
    products = all_data['product_smi'].unique()
    experiments = all_data['experiment_name'].unique() 
    selected_samples = []
    best_exp_per_product = {}
    kept_products = []
    print(f'looking ahead with {n_lookahead} samples per product and {lookahead_total_samples} total samples')
    for product in products:
        product_data = all_data[all_data['product_smi'] == product]
        # Step 1: Take top n from each experiment
        selected_experiments_per_product = []
        lookahead_samples = []
        budget = lookahead_total_samples
        for exp in experiments:
            if budget <= 0:
                # we run out of lookahead budget
                break
            exp_data = product_data[product_data['experiment_name'] == exp]
            top_n = exp_data.head(n_lookahead)
            lookahead_samples.append(top_n)
            budget -= n_lookahead
            selected_experiments_per_product.append(exp)
        lookahead_df = pd.concat(lookahead_samples, ignore_index=True)
        # Step 2: Compute metrics on lookahead samples per experiment
        def compute_metrics(group):
            if selection_property_name == 'reaction_type':
                avg_round_trip = group['round_trip_accuracy'].mean()
                avg_has_name = (group['rxn_insight_NAME']!='OtherReaction').mean()
                return pd.Series({
                    'avg_round_trip': avg_round_trip,
                    'avg_has_name': avg_has_name
                })
            elif selection_property_name == 'tanimoto_immediate':
                earliest_threshold_rank = group[
                    'pred_tanimoto_to_starting_material'
                ].idxmax()-group.index[0]+1
                avg_tanimoto = group['pred_tanimoto_to_starting_material'].mean()
                avg_round_trip = group['round_trip_accuracy'].mean()
                avg_has_name = (group['rxn_insight_NAME'] != 'OtherReaction').mean()
                return pd.Series({
                    'earliest_threshold_rank': earliest_threshold_rank,
                    'avg_tanimoto_to_starting_material': avg_tanimoto,
                    'avg_round_trip': avg_round_trip,
                    'avg_has_name': avg_has_name
                })
            else:
                raise ValueError(f'Property {selection_property_name} not supported')
        lookahead_metrics = lookahead_df.groupby('experiment_name', as_index=False).apply(
            compute_metrics, include_groups=False
        )
        # Sort to find best experiment (earliest rank first, then tie-breakers)
        sort_cols = list(lookahead_metrics.columns.values[1:])
        sort_ascending = [True] + [False] * (len(sort_cols) - 1) # earliest rank ascending, rest descending
        lookahead_metrics_sorted = lookahead_metrics.sort_values(
            by=sort_cols,
            ascending=sort_ascending
        )
        if len(lookahead_metrics_sorted) == 0:
            print(f'no samples found for product {product}')
            continue
        best_experiment = lookahead_metrics_sorted.iloc[0]['experiment_name']
        best_exp_per_product[product] = best_experiment
        kept_products.append(product)
        ## Add best experiment samples first
        best_exp_data = product_data[product_data['experiment_name'] == best_experiment]
        ## Take n from every other experiment
        selected_samples.append(lookahead_df)
        # Add remaining samples from best experiment
        if budget > 0:
            print(f'adding budget={budget} remaining samples from experiment: {best_experiment}')
            # take the highest ranked remaining (of size budget) samples from the best experiment
            best_exp_remaining = best_exp_data.iloc[n_lookahead:n_lookahead+budget]
            selected_samples.append(best_exp_remaining)
    # Combine all selected samples
    result_df = pd.concat(selected_samples, ignore_index=True)
    # add ranking logic
    result_df = result_df.drop_duplicates(subset=[
        'product_smi', 'true_reactants', 'reactant_predictions'
    ])
    # Create summary
    best_experiments_summary = pd.DataFrame({
        'product_smi': kept_products,
        'best_experiment': [best_exp_per_product[p] for p in kept_products]
    })
    return result_df, best_experiments_summary

###############################################################################
#####     old code used to compare two experiments      #######################
###############################################################################
def compare_experiment_pair(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    exp1_name: str,
    exp2_name: str,
    key1: str = 'topk',
    key2: str = 'round_trip_accuracy'
) -> Dict[str, Any]:
    """
    Detailed comparison between two specific experiments.
    Useful for analyzing the effect of changing one parameter.
    """
    # Products with ground truth matches in each experiment
    products_exp1 = set(df1[df1[key1]]['product_smi'].unique()) if key1 in df1.columns else set()
    products_exp2 = set(df2[df2[key2]]['product_smi'].unique()) if key2 in df2.columns else set()
    total_products_exp1 = len(df1['product_smi'].unique())
    total_products_exp2 = len(df2['product_smi'].unique())
    # Set operations
    gained = products_exp2 - products_exp1  # In exp2 but not exp1
    lost = products_exp1 - products_exp2    # In exp1 but not exp2
    maintained = products_exp1 & products_exp2
    return {
        'exp1_name': exp1_name,
        'exp2_name': exp2_name,
        'gained_products': list(gained),
        'lost_products': list(lost),
        'maintained_products': list(maintained),
        'num_gained': len(gained),
        'num_lost': len(lost),
        'num_maintained': len(maintained),
        'net_change': len(gained) - len(lost),
        'exp1_total': len(products_exp1),
        'exp2_total': len(products_exp2),
        'total_products_exp1': total_products_exp1,
        'total_products_exp2': total_products_exp2,
    }

def analyze_ground_truth_coverage_across_experiments(
    experiment_dfs: List[pd.DataFrame],
    experiment_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Analyze which products have ground truth matches across different experiments.
    
    Args:
        experiment_dfs: List of DataFrames, one per experiment
        experiment_names: Optional list of experiment names (must match length of experiment_dfs)
                         If None, will use 'exp_0', 'exp_1', etc.
        
    Returns:
        Dictionary containing:
        - coverage_matrix: DataFrame showing which experiments found each product
        - unique_to_experiment: Products found only in specific experiments
        - summary_stats: Overall statistics across all experiments
    """
    # Generate default names if not provided
    if experiment_names is None:
        experiment_names = [f'exp_{i}' for i in range(len(experiment_dfs))]
    # Validate inputs
    if len(experiment_names) != len(experiment_dfs):
        raise ValueError(f"Length of experiment_names ({len(experiment_names)}) must match "
                        f"length of experiment_dfs ({len(experiment_dfs)})")
    results = {
        'experiment_names': experiment_names,
        'coverage_matrix': None,
        'unique_to_experiment': {},
        'summary_stats': {}
    }
    # Build coverage matrix: which experiments found ground truth for each product
    coverage_data = []
    all_products = set()
    for exp_name, df in zip(experiment_names, experiment_dfs):
        if 'product_smi' in df.columns and 'topk' in df.columns:
            products_with_match = set(df[df['topk']]['product_smi'].unique())
            all_products.update(df['product_smi'].unique())
            
            for product in products_with_match:
                coverage_data.append({
                    'product_smi': product,
                    'experiment': exp_name,
                    'has_match': True
                })
    # Create coverage matrix
    if coverage_data:
        coverage_df = pd.DataFrame(coverage_data)
        coverage_matrix = coverage_df.pivot_table(
            index='product_smi',
            columns='experiment',
            values='has_match',
            fill_value=False,
            aggfunc='any'
        )
        # Reorder columns to match experiment_names order
        coverage_matrix = coverage_matrix[experiment_names]
        results['coverage_matrix'] = coverage_matrix
        # Find products unique to each experiment
        for exp_name in experiment_names:
            if exp_name in coverage_matrix.columns:
                unique_products = coverage_matrix[
                    coverage_matrix[exp_name] &
                    ~coverage_matrix.drop(columns=[exp_name]).any(axis=1)
                ].index.tolist()
                results['unique_to_experiment'][exp_name] = {
                    'products': unique_products,
                    'count': len(unique_products)
                }
        # Summary statistics
        results['summary_stats'] = {
            'total_unique_products': len(all_products),
            'products_with_any_match': len(coverage_matrix),
            'products_found_by_all': coverage_matrix.all(axis=1).sum(),
            'products_found_by_one_only': (coverage_matrix.sum(axis=1) == 1).sum(),
        }
    return results

def print_evaluation_summary(summary: Dict):
    """
    Print a nicely formatted evaluation summary.
    """
    print("=== Manual Synthesis Evaluation Summary ===")
    print(f"Number of experiments: {summary['num_experiments']}")
    print(f"Experiments: {', '.join(summary['experiment_names'])}")
    print()
    print("=== Accuracy Metrics (Product-level) ===")
    for exp_name in summary['experiment_names']:
        print(f"\n{exp_name}:")
        metrics = summary['accuracy_metrics'].get(exp_name, {})
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")
    print("\n=== Route Completion Metrics ===")
    for exp_name in summary['experiment_names']:
        print(f"\n{exp_name}:")
        stats = summary['route_completion'].get(exp_name, {})
        print(f"  Total routes: {stats.get('total_routes', 0)}")
        print(f"  Fully completed: {stats.get('fully_completed_routes', 0)}")
        print(f"  Completion rate: {stats.get('completion_rate', 0):.4f}")
        if stats.get('routes_with_starting_material') is not None:
            print(f"  With starting material: {stats.get('routes_with_starting_material', 0)}")
