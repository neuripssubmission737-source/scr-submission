from typing import Dict, List
import os
import json
import pickle
import time
from collections import defaultdict
from itertools import combinations
import pandas as pd
from syntheseus.search.analysis.route_extraction import iter_routes_time_order
from syntheseus.search.analysis import diversity

from multiguide.dataset.helpers import get_tanimoto
from multiguide.helpers import PROJECT_ROOT
from multiguide.evaluation.helpers import jaccard_similarity

def calculate_route_completion_rates(
    results: Dict[str, pd.DataFrame],
    true_routes: List[Dict],
    use_starting_material: bool = False,
    max_steps: int = 15
) -> Dict[str, Dict]:
    """
    Calculate route completion with mixed parameter analysis.
    
    Returns both individual parameter results and mixed parameter results.
    """
    # Calculate mixed parameter completion (your preferred method)
    mixed_results = calculate_mixed_param_route_completion(
        results, true_routes, use_starting_material, max_steps
    )
    # Analyze parameter effectiveness
    param_analysis = analyze_parameter_effectiveness(mixed_results)
    return {
        'mixed_param_completion': mixed_results,
        'parameter_analysis': param_analysis
    }

def calculate_mixed_param_route_completion(
    results: Dict[str, pd.DataFrame],
    true_routes: List[Dict],
    use_starting_material: bool = False,
    max_steps: int = 15,
    starting_material_key: str = 'route_most_similar_starting_material'
) -> Dict:
    """
    Calculate route completion allowing mixed parameters across steps.
    Each step can use the best result from any parameter combination.
    
    Args:
        results: Dict mapping experiment names to DataFrames
        true_routes: List of ground truth routes  
        use_starting_material: Whether to check for starting material constraints
        max_steps: Maximum number of steps to consider per route
    
    Returns:
        Dict with route completion statistics and parameter tracking
    """
    # Group by reaction step first
    #step_grouped = group_experiments_by_reaction_step(results)
    route_stats = {
        'total_routes': 0,
        'fully_completed_routes': 0,
        'completion_rate': 0.0,
        'routes_with_starting_material': 0 if use_starting_material else None,
        #'available_steps': sorted(step_grouped.keys()),
        'route_details': [],  # Store per-route details
        'step_param_usage': defaultdict(lambda: defaultdict(int))  # Track which params work for each step
    }
    #print(f"Available reaction steps: {sorted(step_grouped.keys())}")
    for route_idx, route in enumerate(true_routes):
        route_stats['total_routes'] += 1
        steps_solved = 0
        route_has_starting_material = False
        route_detail = {
            'route_idx': route_idx,
            'main_target': route.get('main_target', ''),
            'total_steps': min(len(route['route']), max_steps),
            'steps_solved': 0,
            'step_results': []  # Store which param worked for each step
        }
        for reaction_idx, reaction in enumerate(route['route']):
            if reaction_idx > max_steps:
                break
            true_product = reaction.split('>>')[0]
            true_reactants = reaction.split('>>')[1]
            starting_material = route[starting_material_key] # NOTE: assume we use the latest route file now
            step_result = {
                'reaction_idx': reaction_idx,
                'true_product': true_product,
                'true_reactants': true_reactants,
                'true_distance_to_starting_material': get_tanimoto(starting_material, true_reactants),
                'solved': False,
                'rank_of_solution': None,
                'working_params': [],
                'has_starting_material': [],
                'num_samples': [],
                'min_pred_tanimoto_to_starting_material': [],
                'max_pred_tanimoto_to_starting_material': [],
                'mean_pred_tanimoto_to_starting_material': [],
                'true_tanimoto_to_starting_material': [],
                'avg_target_class_matches': []
            }  
            # Check all parameter combinations for this step
            reactions_in_one_step_per_combo = []
            for param_combo, df in results.items():
                product_results = df[df['product_smi'] == true_product]
                if len(product_results) > 0 and 'topk' in product_results.columns:
                    step_result['working_params'].append(param_combo)
                    # only compute this in combos with the correct reactant
                    step_result['min_pred_tanimoto_to_starting_material'].append(product_results['pred_tanimoto_to_starting_material'].min())
                    step_result['max_pred_tanimoto_to_starting_material'].append(product_results['pred_tanimoto_to_starting_material'].max())
                    step_result['mean_pred_tanimoto_to_starting_material'].append(product_results['pred_tanimoto_to_starting_material'].mean())
                    step_result['true_tanimoto_to_starting_material'].append(get_tanimoto(starting_material, true_reactants))
                    step_result['has_starting_material'].append(product_results['reactant_predictions'].apply(
                        lambda x: starting_material in x.split('.')
                    ).any())
                    step_result['avg_target_class_matches'].append((product_results['target_class'] == product_results['pred_class']).mean())
                    step_result['num_samples'].append(len(product_results))
                    reactions_in_one_step_per_combo.append(product_results['reactant_predictions'].tolist())
                    # Track parameter usage statistics
                    route_stats['step_param_usage'][reaction_idx][param_combo] += 1
                    if product_results['topk'].any():
                        step_result['solved'] = True
                        step_result['rank_of_solution'] = product_results['topk'].reset_index(drop=True).idxmax()
            # Compute pairwise Jaccard similarities between parameter combinations
            if len(reactions_in_one_step_per_combo) > 1:
                param_combos = list(step_result['working_params'])
                jaccard_matrix = {}
                for (idx1, reactions1), (idx2, reactions2) in combinations(enumerate(reactions_in_one_step_per_combo), 2):
                    combo1 = param_combos[idx1]
                    combo2 = param_combos[idx2]
                    similarity = jaccard_similarity(reactions1, reactions2)
                    jaccard_matrix[(combo1, combo2)] = similarity
                # Store in step_result if needed
                step_result['jaccard_similarities'] = jaccard_matrix
                # Optional: compute average similarity for this step
                if jaccard_matrix:
                    step_result['mean_jaccard_similarity'] = sum(jaccard_matrix.values()) / len(jaccard_matrix)
            route_detail['step_results'].append(step_result)
            if step_result['solved']:
                steps_solved += 1
        route_detail['steps_solved'] = steps_solved
        route_stats['route_details'].append(route_detail)
        # Check if route is fully completed
        total_steps = min(len(route['route']), max_steps)
        if steps_solved == total_steps:
            route_stats['fully_completed_routes'] += 1
            if route_has_starting_material:
                route_stats['routes_with_starting_material'] += 1
    # Calculate completion rate
    if route_stats['total_routes'] > 0:
        route_stats['completion_rate'] = (route_stats['fully_completed_routes'] /
                                        route_stats['total_routes'])
    return route_stats

def analyze_parameter_effectiveness(
    route_completion_results: Dict
) -> Dict:
    """
    Analyze which parameters are most effective for each step.
    
    Args:
        route_completion_results: Results from calculate_mixed_param_route_completion
    
    Returns:
        Analysis of parameter effectiveness per step
    """
    step_param_usage = route_completion_results['step_param_usage']
    total_routes = route_completion_results['total_routes']
    analysis = {
        'step_analysis': {},
        'overall_param_ranking': defaultdict(int)
    }
    for step_idx, param_counts in step_param_usage.items():
        step_analysis = {
            'total_success_count': sum(param_counts.values()),
            'param_success_rates': {},
            'best_param': None,
            'best_success_rate': 0
        }
        for param, count in param_counts.items():
            success_rate = count / total_routes
            step_analysis['param_success_rates'][param] = {
                'count': count,
                'success_rate': success_rate
            }
            # Track overall parameter effectiveness
            analysis['overall_param_ranking'][param] += count
            # Track best parameter for this step
            if success_rate > step_analysis['best_success_rate']:
                step_analysis['best_success_rate'] = success_rate
                step_analysis['best_param'] = param
        analysis['step_analysis'][step_idx] = step_analysis
    return analysis

def extract_reactions(pathway):
    """
    Extract all reactions from a single retrosynthetic pathway.
    
    Args:
        pathway: A single pathway dictionary (one element from your data)
    
    Returns:
        List of reaction dictionaries
    """
    reactions = []
    
    def traverse(node):
        if node.get('type') == 'reaction':
            # reactions.append({
            #     'smiles': node.get('smiles', ''),
            #     'template': node.get('template', [])
            # })
            reactions.append(node['smiles'])
        
        # Recursively process children
        if 'children' in node:
            for child in node['children']:
                traverse(child)
    
    # Start traversal
    traverse(pathway)
    return reactions

def extract_routes_for_target(
    config, target_idx
):
    '''
        Extract routes for a given target index.
    '''
    if config.search.type=='desp':
        return extract_routes_for_target_desp(config, target_idx)
    elif config.search.type=='retro_star':
        return extract_routes_for_target_retro_star(config, target_idx)
    else:
        raise ValueError(f'Invalid search type: {config.search.type}')

def extract_routes_for_target_desp(
    config, target_idx
):
    '''
        Extract routes for a given target index from a desp output object.
    '''
    routes_path = os.path.join(
        PROJECT_ROOT,
        'experiments', 
        config.general.experiment_group,
        config.general.experiment_params,
        config.general.experiment_name,
        f'strategy_{config.search.strategy}',
        f'graphs_for_mol{target_idx}',
        'output_graph.pkl'
    )
    search_stats_path = os.path.join(
        PROJECT_ROOT,
        'experiments',
        config.general.experiment_group,
        config.general.experiment_params,
        config.general.experiment_name,
        f'strategy_{config.search.strategy}',
        f'graphs_for_mol{target_idx}',
        'search_stats.pkl'
    )
    search_stats = pickle.load(open(search_stats_path, 'rb'))
    routes = pickle.load(
        open(routes_path, 'rb')
    )
    if routes is None:
        routes = []
    routes_as_array = [extract_reactions(route) for route in routes]
    search_stats['num_unique_routes'] = len(routes_as_array)
    # TODO: count number of unique routes
    return routes_as_array, len(routes_as_array), search_stats

def extract_routes_for_target_retro_star(
    config,
    target_idx
):
    '''
        Extract routes for a given target index.

        Args:
            config: config object
            target_idx: index of the target molecule

        Returns:
            packing_set: list of routes in SynthesisGraph format (i.e. containing only reactions)
    '''
    print(f'======= processing molecule {target_idx}')
    output_graph_dir = os.path.join(
        PROJECT_ROOT,
        'experiments',
        config.general.experiment_group,
        config.general.experiment_params,
        config.general.experiment_name, # experiment subfolder
        f'strategy_{config.search.strategy}',
        f'graphs_for_mol{target_idx}'
    )
    output_graph_path = os.path.join(
        output_graph_dir,
        'output_graph.pkl'
    )
    search_stats_path = os.path.join(
        output_graph_dir,
        'search_stats.pkl'
    )
    #try:
    with open(output_graph_path, 'rb') as f:
        output_graph = pickle.load(f)
    with open(search_stats_path, 'rb') as f:
        search_stats = pickle.load(f)
    # except Exception as e:
    #     print(f'======= Graph {output_graph_path} not found')
    #     return None, None, None
    ## Extract the routes simply in the order they were found.
    print('======= extracting routes')
    # TODO: append the target smiles to the metrics dictionary
    start_time = time.time()
    routes = list(
        iter_routes_time_order(
            output_graph,
            max_routes=config.search.max_routes_to_extract
        )
    )
    print(f'Extracted {len(routes)} routes in {time.time()-start_time} seconds')
    # get unique routes
    _, routes_objects = compute_diversity(
        output_graph,
        routes,
        return_packing_set=True,
        config=config
    )
    # TODO: very temporary hack, fix this to be able to handle routes object directly instead of packing set.
    # For now this computes the right num_unique_routes, while earlier code transforms routes to packing set.
    num_unique_routes, _ = compute_diversity(
        output_graph,
        routes,
        return_packing_set=True,
        config=None
    )
    print(f'======= {num_unique_routes} unique routes found with {config.search.diversity_radius} radius')
    print(f'======= original num of routes: {len(routes)}')
    search_stats['num_unique_routes'] = num_unique_routes
    return routes_objects, num_unique_routes, search_stats

def compute_diversity(
    output_graph, routes, return_packing_set=False, config=None
):
    '''
    Compute the diversity of the routes.
    '''
    routes_objects = [output_graph.to_synthesis_graph(route) for route in routes]
    packing_set = diversity.estimate_packing_number(
        routes=routes_objects,
        distance_metric=diversity.reaction_jaccard_distance,
        radius=config.search.diversity_radius if config else 0.99 # because comparison uses ">", not ">="
    )
    if return_packing_set:
        return len(packing_set), packing_set
    else:
        return len(packing_set)

def load_ground_truth_routes(
    config
):
    ''' 
    Load the ground truth routes.
    '''
    # read ground truth route
    ground_truth_route_path = os.path.join(PROJECT_ROOT,
                                            'data',
                                            config.route_dataset.type,
                                            config.route_dataset.path)
    with open(ground_truth_route_path, 'r', encoding='utf-8') as f:
        ground_truth_routes = json.load(f)
    return ground_truth_routes
