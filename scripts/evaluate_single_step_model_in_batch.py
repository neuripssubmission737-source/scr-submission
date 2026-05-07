'''
try sampling and evaluating in batches
'''
import os
import gc
from unittest.mock import MagicMock
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import time
import hydra
import pandas as pd
import torch

from multiguide.helpers import set_seed
from multiguide.dataset.helpers import get_batch
from multiguide.dataset.helpers import parse_batch_to_reaction_data
from multiguide.evaluation.helpers import define_single_step_model
from multiguide.evaluation.helpers import get_rows_per_batch, save_df
from multiguide.evaluation.reaction_metrics import predict_precursors_for_batch
from multiguide.evaluation.reaction_metrics import evaluate_precursors_for_batch
from multiguide.evaluation.helpers import define_property_predictor
from multiguide.evaluation.helpers import define_round_trip_model
from multiguide.training.helpers import setup_wandb

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Mock the problematic RDKit drawing modules
sys.modules['rdkit.Chem.Draw.rdMolDraw2D'] = MagicMock()
sys.modules['rdkit.Chem.Draw'] = MagicMock()

@hydra.main(config_path='../configs', config_name='config.yaml')
def sample_in_batch(config):
    '''
        This function samples and evaluates in batches.
        Args:
            config: the config object
        Returns:
            None
    '''
    if config.classifier_guidance.model.binary_classifier:
        assert config.classifier_guidance.eval.target_reaction_type is not None, 'Target reaction type must be specified for binary classifier'
    set_seed(config.general.seed)
    run = setup_wandb(config) # using wandb mainly to track gpu usage for now
    print(f'======== Seed: {config.general.seed}')
    print(f'======== Start idx: {config.single_step_evaluation.start_idx}')
    print(f'======== End idx: {config.single_step_evaluation.end_idx}')
    start_idx = config.single_step_evaluation.start_idx
    end_idx = config.single_step_evaluation.end_idx
    batch = get_batch(config)
    # true_reactants_smi = 'CS(=O)(=O)Cl.N#CCC1(CO)CC1'
    # product_smi = 'CS(=O)(=O)OCC1(CC#N)CC1'
    # target_class = 1
    # batch = [('c1cc2cc(OC)ccc2cc1OC.C(=O)(Cl)c1ccc(OCCN2CCCCC2)cc1', 'c1cc2cc(OC)ccc2c(C(=O)c2ccc(OCCN3CCCCC3)cc2)c1O', 2, None, None, None, None, None, None, None, None, None)]
    # batch = [('C1(I)(Sc2ccccc2)CC1.Oc1ccc([N+](=O)[O-])c(Cl)n1', 'C1(Oc2ccc([N+](=O)[O-])c(Cl)n2)(Sc2ccccc2)CC1', 0, None, None, None, None, None, None, None, None, None)]
    # batch = [('COc1ccc2nccc(C(N)CC[C@@H]3CCN(CCSc4cccs4)C[C@@H]3C(=O)O)c2c1',
    # 'COC(=O)[C@H]1CN(CCSc2cccs2)CC[C@H]1CCC(N)c1ccnc2ccc(OC)cc12', 5, None,
    # None, None, None, None, None, None, None, None)]
    # CC1(F)CC(F)(F)[C@@](C)(c2cc(N)ccc2F)NC1=O
    # CC1(F)CC(F)(F)[C@@](C)(c2cc([N+](=O)[O-])ccc2F)NC1=O
    # 6
    # batch = [('CC1(F)CC(F)(F)[C@@](C)(c2cc(N)ccc2F)NC1=O',
    # 'CC1(F)CC(F)(F)[C@@](C)(c2cc([N+](=O)[O-])ccc2F)NC1=O', 6, None,
    # None, None, None, None, None, None, None, None)]
    # # CC1(C)COCc2nc3cnc(Br)cc3n21 CC(C)(CO)n1c(CO)nc2cnc(Br)cc21 0
    #batch = [('CC#CCn1c(Br)nc(C(=O)OC)c1C(=O)OC','CC#CCn1c(Br)nc(C=O)c1C(=O)OC', 6, None, None, None, None, None, None, None, None, None)]
    #config.classifier_guidance.guidance_scale = 10
    print('Running on classifier_guidance.name: ', config.classifier_guidance.name)
    model = define_single_step_model(config)
    if config.search.steered:
        property_predictor, property_checkpoint = define_property_predictor(config)
    else:
        property_predictor, property_checkpoint = None, None
    round_trip_model = define_round_trip_model(config)
    reactions = parse_batch_to_reaction_data(
        batch,
        start_idx
    )
    all_rows = []
    for reaction_idx, reaction in enumerate(reactions):
        print(f'======== Reaction {reaction_idx} of {len(reactions)}, product: {reaction.product},  target_class: {reaction.target_class}, ground_truth_class: {reaction.ground_truth_class}')
        start_time = time.time()
        with torch.no_grad():
            results = predict_precursors_for_batch(
                model,
                config,
                [reaction]
            )
        sampling_time_s = time.time() - start_time
        print(f'======== Sampling time: {sampling_time_s} seconds')
        rows = get_rows_per_batch([reaction], results)
        for row in rows:
            row['sampling_time_s'] = sampling_time_s
        all_rows.extend(rows)
        del results
        gc.collect()
        torch.cuda.empty_cache()
    # get dataframe
    df = pd.DataFrame(all_rows)
    out_path = save_df(df, config, f'sampled_start{start_idx}_end{end_idx}.csv')
    print(f'======== Sampled df saved to {out_path}')
    if len(df) == 0:
        print(f'WARNING: No results produced (empty DataFrame). Skipping evaluation.')
        return
    if config.classifier_guidance.model.binary_classifier and df['target_class'].nunique() == 2:
        print('Converting property for binary classifier...')
        # NOTE: target_class is used as target class for evaluation, so can just override it here
        # can always retrieve the ground truth class from the dataset
        df['target_class'] = int(config.classifier_guidance.eval.target_reaction_type)
    print(f'df["target_class"].value_counts(): {df["target_class"].value_counts()}')
    print(f'len(df): {len(df)}')
    # evaluate dataframe
    # sampled_dir = os.path.join(
    #     PROJECT_ROOT,
    #     'experiments',
    #     config.general.experiment_group,
    #     config.general.experiment_params,
    #     config.general.experiment_name
    # )
    # os.makedirs(sampled_dir, exist_ok=True)
    # sampled_path = os.path.join(
    #     sampled_dir,
    #     f'sampled_start{start_idx}_end{end_idx}.csv'
    # )
    # df = pd.read_csv(sampled_path)
    #print(f'======== Loaded df from {sampled_path}')
    if len(df) > 0:
        start_time = time.time()
        torch.cuda.empty_cache()
        gc.collect()
        with torch.no_grad():
            df = evaluate_precursors_for_batch(
                df,
                config,
                property_predictor,
                property_checkpoint,
                round_trip_model
            )
        evaluation_time_s = time.time() - start_time
        print(f'======== Evaluating time: {evaluation_time_s} seconds')
        df['evaluation_time_s'] = evaluation_time_s
        out_path = save_df(df, config, f'evaluated_start{start_idx}_end{end_idx}.csv')
        print(f'======== Evaluated df saved to {out_path}')
        if config.general.wandb.mode == 'online':
            run.finish()

if __name__ == '__main__':
    sample_in_batch()
