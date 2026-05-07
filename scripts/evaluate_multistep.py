import time
import os
import sys
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
import hydra

from multiguide.helpers import PROJECT_ROOT
from multiguide.dataset.helpers import extract_reaction_smiles
from multiguide.evaluation.route_metrics import load_ground_truth_routes, extract_routes_for_target
from multiguide.dataset.helpers import canonicalize_and_construct_reaction
from multiguide.evaluation.reaction_metrics import evaluate_precursors_for_batch
from multiguide.evaluation.helpers import define_property_predictor, define_round_trip_model

@hydra.main(config_path='../configs', config_name='config.yaml')
def evaluate_multistep(config):
    '''
    Evaluate the multistep synthesis results.
    Args:
        config: the config object

    Returns:
        None
    '''
    ground_truth_routes = load_ground_truth_routes(config)
    data = []
    end_idx = min(config.multi_step_evaluation.route_end_idx, len(ground_truth_routes))
    for target_idx in range(
        config.multi_step_evaluation.route_start_idx,
        end_idx
    ):
        try:
            print(f'======= processing target {target_idx}')
            gt_route = ground_truth_routes[target_idx]
            start_time = time.time()
            routes, _, search_stats = extract_routes_for_target(
                config,
                target_idx
            )
            if routes is None:
                print(f'======= no routes found for target {target_idx}')
                continue
            print(f'======= extracted {len(routes)} routes in {time.time() - start_time} seconds')
            if len(routes)==0:
                result = {
                    'product_smi': 'C',
                    'reactant_predictions': 'O',
                    'reactions': 'O>>C',
                    'true_product_cano': 'Br',
                    'true_reactants': 'N',
                    'true_reaction_cano': 'N>>Br',
                    'target_class': -2,
                    'sample_route_idx': -1,
                    'target_idx': target_idx,
                    'true_route_length': len(gt_route['route']),
                    'original_target': 'S',
                    'original_starting_material': 'F',
                    'solved': False
                }
                result.update(search_stats)
                data.append(result)
            for route_idx, route in enumerate(routes):
                print(f'length of gt route: {len(gt_route["route"])}')
                reactions = route if config.search.type=='desp' else route.nodes()
                print(f'length of route {route_idx}: {len(reactions)}')
                for reaction_idx, reaction in enumerate(reactions):
                    product_smi, reactant_predictions = extract_reaction_smiles(reaction)
                    # NOTE: canonicalize the product might not be necessary
                    # (already handled by syntheseus,
                    # but good to have this as fall back)
                    predicted_reaction_cano, predicted_reactants_cano, predicted_product_cano = \
                    canonicalize_and_construct_reaction(
                        product_smi,
                        reactant_predictions
                    )
                    if reaction_idx < len(gt_route['route']):
                        # NOTE: handle the case of a branching route where the predicted reactions
                        # have a different order to ground truth reactions
                        if predicted_reaction_cano in gt_route['route']:
                            index_of_true_reaction = gt_route['route'].index(predicted_reaction_cano)
                        else:
                            index_of_true_reaction = reaction_idx
                        true_reaction_retro = gt_route['route'][index_of_true_reaction]
                        true_reaction_cano, true_reactants_cano, true_product_cano = \
                        canonicalize_and_construct_reaction(
                            product_smi=true_reaction_retro.split('>>')[0],
                            reactants_smi=true_reaction_retro.split('>>')[-1]
                        )
                    else:
                        # if the predicted route is longer than the true route
                        true_reactants_cano = 'N'
                        true_product_cano = 'Br'
                        true_reaction_cano = 'N>>Br'
                    result = {
                        'product_smi': predicted_product_cano,
                        'reactant_predictions': predicted_reactants_cano,
                        'reactions': predicted_reaction_cano,
                        'true_product_cano': true_product_cano,
                        'true_reactants': true_reactants_cano,
                        'true_reaction_cano': true_reaction_cano,
                        'target_class': gt_route['reaction_data'][true_reaction_cano]['reaction_type'] \
                            if true_reaction_cano in gt_route['reaction_data'] else -2,
                        'sample_route_idx': route_idx,
                        'target_idx': target_idx,
                        'true_route_length': len(gt_route['route']),
                        'original_target': gt_route['main_target'],
                        'original_starting_material': gt_route[
                            config.classifier_guidance.starting_material_key
                        ],
                        'solved': True
                    }
                    result.update(search_stats)
                    data.append(result)
        except Exception:
            print(f'ERROR: target {target_idx} failed. Skipping.')
            traceback.print_exc()
            continue

    if len(data) > 0:
        df = pd.DataFrame(data)
        property_predictor, property_checkpoint = define_property_predictor(config)
        round_trip_model = define_round_trip_model(config)
        df = evaluate_precursors_for_batch(df, config, property_predictor, property_checkpoint, round_trip_model)
        out_dir = os.path.join(
            PROJECT_ROOT,
            'experiments', 
            'search',
            config.search.type,
            config.general.experiment_name,
            f'strategy_{config.search.strategy}',
            'evaluations'
        )
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(
            out_dir,
            f'evaluation_start{config.multi_step_evaluation.route_start_idx}'+\
            f'_end{config.multi_step_evaluation.route_end_idx}.csv'
        )
        df.to_csv(out_path, index=False)
        print(f'Done evaluating. Saved to {out_path}')
    else:
        print('No data to evaluate.')

if __name__ == "__main__":
    evaluate_multistep()