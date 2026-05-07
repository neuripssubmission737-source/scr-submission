"""Inference wrapper for the MHNreact model.

Paper: https://arxiv.org/abs/2104.03279
Code: https://github.com/ml-jku/mhn-react

The original MHNreact code is released under the BSD-2-Clause license.
"""

import json
from collections import defaultdict
from functools import partial
from typing import List, Sequence
import pandas as pd

from tqdm.contrib import concurrent

from syntheseus.interface.molecule import Molecule
from syntheseus.interface.reaction import SingleProductReaction
from syntheseus.reaction_prediction.inference.base import ExternalBackwardReactionModel
from syntheseus.reaction_prediction.utils.inference import (
    get_unique_file_in_dir,
    process_raw_smiles_outputs_backwards,
)
from syntheseus.reaction_prediction.utils.misc import cpu_count, suppress_outputs

def load_dataset_from_csv(
    csv_path='', split_col='split', input_col='prod_smiles', ssretroeval=False, reactants_col='reactants_can', 
    ret_df=False, filter_by_reaction_type=None
):
    """loads the dataset from a CSV file containing a split-column, and input-column which can be defined,
    as well as a 'reaction_smarts' column containing the extracted template, a 'label' column (the index of the template)
    :returns

    """
    print('loading X, y from csv')
    df = pd.read_csv(csv_path)
    X = {}
    y = {}

    if filter_by_reaction_type is not None:
        print(f'Filtering templates by reaction type: {filter_by_reaction_type}')
        print(f'Number of templates before filtering: {len(df)}')
        df = df[df['class'] == filter_by_reaction_type]
        print(f'Number of templates after filtering: {len(df)}')

    for spli in set(df[split_col]):
        #X[spli] = list(df[df[split_col]==spli]['prod_smiles'].apply(lambda k: [k]))
        X[spli] = list(df[df[split_col]==spli][input_col].apply(lambda k: [k]))
        y[spli] = (df[df[split_col]==spli]['label']).values
        print(spli, len(X[spli]), 'samples')

    # template to dict
    tmp = df[['reaction_smarts','label']].drop_duplicates(subset=['reaction_smarts','label']).sort_values('label')
    tmp.index= tmp.label
    template_list = tmp['reaction_smarts'].to_dict()
    print(len(template_list),'templates')

    if ssretroeval:
        # setup for ttest
        test_reactants_can = list(df[df[split_col]=='test'][reactants_col])

        only_in_test = set(y['test']) - set(y['train']).union(set(y['valid']))
        print('obfuscating', len(only_in_test), 'templates because they are only in test')
        for ii in only_in_test:
                template_list[ii] = 'CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC.CCCCCCCCCCCCCCCCCCCCCCCCCCC.CCCCCCCCCCCCCCCCCCCCCC>>CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC.CCCCCCCCCCCCCCCCCCCCC' #obfuscate them
        if ret_df:
            return X, y, template_list, test_reactants_can, df
        return X, y, template_list, test_reactants_can

    if ret_df:
        return X, y, template_list, None, df
    return X, y, template_list, None

class MHNreactWithReactionTypeFilterModel(ExternalBackwardReactionModel):
    def __init__(
        self,
        *args,
        use_FPF: bool = True,
        num_processes: int = cpu_count(),
        chunksize: int = 64,
        num_additional_templates_to_run: int = 1000,
        filter_by_reaction_type: int = None,
        **kwargs,
    ) -> None:
        """Initializes the MHNreact model wrapper.

        Assumed format of the model directory:
        - `model_dir` contains the model checkpoint as the only `*.pt` file
        - `model_dir` contains the config as the only `*.json` file
        - `model_dir` contains the data file as the only `*.csv.gz` file
        """
        super().__init__(*args, **kwargs)

        import torch
        from mhnreact import data, model

        with open(get_unique_file_in_dir(self.model_dir, pattern="*.json"), "r") as conf:
            conf_dict = json.load(conf)
        conf_dict["device"] = self.device

        conf = model.ModelConfig(**conf_dict)
        self.model = model.MHN(config=conf)

        self.use_FPF = use_FPF
        self.num_processes = num_processes
        self.chunksize = chunksize
        self.num_additional_templates_to_run = num_additional_templates_to_run

        params = torch.load(
            get_unique_file_in_dir(self.model_dir, pattern="*.pt"), map_location=self.device
        )
        # NOTE: this is the part changed from syntheseus's MHNreact model
        #########################################################
        #with suppress_outputs():
            # Load templates.
        _, _, template_list, _ = load_dataset_from_csv(
            get_unique_file_in_dir(self.model_dir, pattern="*.csv.gz"), ssretroeval=True, filter_by_reaction_type=filter_by_reaction_type
        )
        #########################################################

        self.model.template_list = list(template_list.values())
        self.template_product_smarts = [str(s).split(">")[0] for s in self.model.template_list]

        self.model.load_state_dict(params, strict=False)
        if "templates+noise" in params.keys():
            if filter_by_reaction_type is not None:
                # When filtering by reaction type, we must restrict template embeddings
                # to only the filtered templates. template_list (from filtered CSV) contains
                # the filtered templates keyed by their original label indices.
                filtered_label_indices = sorted(template_list.keys())
                self.model.templates = params["templates+noise"][filtered_label_indices]
                print(f'Filtered templates+noise from {params["templates+noise"].shape[0]} to {self.model.templates.shape[0]} for reaction type {filter_by_reaction_type}')
            else:
                self.model.templates = params["templates+noise"]
        else:
            assert (
                conf_dict["concat_rand_template_thresh"] == -1
            ), "No templates+noise in checkpoint, but concat_rand_template_thresh is not -1"
            assert (
                conf_dict["template_fp_type2"] is None
            ), "currently no support for template_fp_type2"
            self.model.set_templates(
                self.model.template_list,
                which=conf_dict.get("template_fp_type"),
                fp_size=conf_dict.get("fp_size"),
                radius=conf_dict.get("fp_radius"),
                learnable=False,
                njobs=conf_dict.get("njobs", self.num_processes),
                only_templates_in_batch=conf_dict.get("only_templates_in_batch", False),
            )
        self.model.eval()
        self.model.X = self.model.template_encoder(self.model.templates)

    def get_parameters(self):
        return self.model.parameters()

    def _get_reactions(
        self, inputs: List[Molecule], num_results: int
    ) -> List[Sequence[SingleProductReaction]]:
        import pandas as pd
        import torch

        input_smiles_list = [inp.smiles for inp in inputs]

        with torch.no_grad():
            # Compute probabilities ranking the templates for each molecule.
            template_scores = self.model.forward_smiles(input_smiles_list)
            template_scores = self.model.softmax(template_scores)

            # Cap topk at available template count (matters when filtering by
            # reaction type leaves fewer templates than the requested top_k).
            topk_n = min(
                num_results + self.num_additional_templates_to_run,
                template_scores.shape[1],
            )
            top_k_templates = (
                torch.topk(
                    template_scores,
                    topk_n,
                    dim=1,
                    largest=True,
                )[1]
                .reshape(len(inputs), -1)
                .tolist()
            )
            template_scores = template_scores.detach().cpu().numpy()

        # Run templates.
        from mhnreact.molutils import smarts2appl
        from mhnreact.retroeval import run_templates

        if self.use_FPF:
            appl = smarts2appl(
                input_smiles_list, self.template_product_smarts, njobs=self.num_processes
            )

        batch_idxs = []
        templates_to_apply = []
        for batch_idx, top_templates in enumerate(top_k_templates):
            for template in top_templates:
                # If `use_FPF` perform an extra filter to weed out most inapplicable templates.
                if (not self.use_FPF) or ((appl[1][appl[0] == batch_idx] == template).any()):
                    batch_idxs.append(batch_idx)
                    templates_to_apply.append(template)

        # Temporarily disable tqdm (just the particular function used in MHNreact).
        process_map_orig = concurrent.process_map
        concurrent.process_map = partial(concurrent.process_map, disable=True)

        prod_idx_reactants, _ = run_templates(
            input_smiles_list,
            templates=self.model.template_list,
            appl=[batch_idxs, templates_to_apply],
            njobs=self.num_processes,
            chunksize=self.chunksize,
        )

        concurrent.process_map = process_map_orig

        # Now aggregate over same outcome (parts copied from `utils.sort_by_template_and_flatten`,
        # which does not expose the summed probabilities) and build the prediction objects.

        batch_predictions: List[Sequence[SingleProductReaction]] = []
        for idx in range(len(template_scores)):
            idx_prod_reactants = defaultdict(list)
            for k, v in prod_idx_reactants[idx].items():
                for iv in v:
                    idx_prod_reactants[iv].append(template_scores[idx, k])
            d2 = {k: sum(v) for k, v in idx_prod_reactants.items()}

            if len(d2) == 0:
                results = []
                probs = []
            else:
                df_sorted = pd.DataFrame.from_dict(d2, orient="index").sort_values(
                    0, ascending=False
                )

                # Limit to `num_results` results.
                df_sorted = df_sorted.iloc[:num_results, :]

                results = df_sorted.index.tolist()
                probs = df_sorted.values.ravel().tolist()

            batch_predictions.append(
                process_raw_smiles_outputs_backwards(
                    input=inputs[idx],
                    output_list=results,
                    metadata_list=[{"probability": probability} for probability in probs],
                )
            )

        return batch_predictions


