"""Inference wrapper for the LocalRetro model.

Paper: https://pubs.acs.org/doi/10.1021/jacsau.1c00246
Code: https://github.com/kaist-amsg/LocalRetro

The original LocalRetro code is released under the Apache 2.0 license.
Parts of this file are based on code from the GitHub repository above.
"""

import pandas as pd
import os
from pathlib import Path
from typing import Any, List, Sequence
from typing import Optional
from syntheseus.interface.models import InputType, ReactionType

from syntheseus.interface.molecule import Molecule
from syntheseus.interface.reaction import SingleProductReaction
from syntheseus.reaction_prediction.inference.base import ExternalBackwardReactionModel
from syntheseus.reaction_prediction.utils.inference import (
    get_unique_file_in_dir,
    process_raw_smiles_outputs_backwards,
)
from syntheseus.reaction_prediction.utils.misc import suppress_outputs


from local_retro.scripts.utils import mkdir_p
from local_retro.LocalTemplate.template_decoder import *

def get_k_predictions(test_id, args):
    '''
    Overriding this function mainly to add logging statements.
    '''
    raw_prediction = args['raw_predictions'][test_id]
    all_prediction = []
    class_prediction = []
    product = raw_prediction[0]
    predictions = raw_prediction[1:]
    for prediction in predictions:
        mol, pred_site, template, template_info, score = read_prediction(product, prediction, args['atom_templates'], args['bond_templates'], args['template_infos'])
        local_template = '>>'.join(['(%s)' % smarts for smarts in template.split('_')[0].split('>>')])
        decoded_smiles = decode_localtemplate(mol, pred_site, local_template, template_info)
        try:
            decoded_smiles = decode_localtemplate(mol, pred_site, local_template, template_info)
            if decoded_smiles == None or str((decoded_smiles, score)) in all_prediction:
                continue
        except Exception as e:
#                     print (e)
            continue
        all_prediction.append(str((decoded_smiles, score)))

        if args['rxn_class_given']:
            print(f'rxn_class_given is True, test_rxn_class: {args["test_rxn_class"]}, test_id: {test_id}')
            rxn_class = args['test_rxn_class'][test_id]
            # Convert 0-based class_to_idx to 1-based Schneider class (template_rxnclass.csv columns are '1'-'10')
            schneider_class = str(int(rxn_class) + 1)
            if schneider_class not in args['templates_class'].columns:
                print(f'WARNING: Schneider class {schneider_class} (from class_to_idx {rxn_class}) not in template_rxnclass.csv columns, skipping filter')
                class_prediction = all_prediction[:args['top_k']]
                break
            print(f"len(templates) {len(args['templates_class'][schneider_class].values)}")
            if template in args['templates_class'][schneider_class].values:
                print(f'template {template} is in templates_class[{schneider_class}]')
                class_prediction.append(str((decoded_smiles, score)))
            if len (class_prediction) >= args['top_k']:
                break

        elif len (all_prediction) >= args['top_k']:
            break
    return (test_id, (all_prediction, class_prediction))

class LocalRetroWithReactionTypeFilterModel(ExternalBackwardReactionModel):
    def __init__(self, *args, use_reaction_type_filter: bool = False, **kwargs) -> None:
        """Initializes the LocalRetro model wrapper.

        Assumed format of the model directory:
        - `model_dir` contains the model checkpoint as the only `*.pth` file
        - `model_dir` contains the config as the only `*.json` file
        - `model_dir/data` contains `*.csv` data files needed by LocalRetro
        """
        super().__init__(*args, **kwargs)

        from local_retro.Retrosynthesis import load_templates
        from local_retro.scripts.utils import init_featurizer, load_model

        data_dir = Path(self.model_dir) / "data"
        self.args = init_featurizer(
            {
                "mode": "test",
                "device": self.device,
                "model_path": get_unique_file_in_dir(self.model_dir, pattern="*.pth"),
                "config_path": get_unique_file_in_dir(self.model_dir, pattern="*.json"),
                "data_dir": data_dir,
                "rxn_class_given": False,
            }
        )
        if use_reaction_type_filter:
            self.args['templates_class'] = pd.read_csv(os.path.join(self.model_dir, 'data', 'template_rxnclass.csv'))
        else:
            self.args['templates_class'] = None

        #with suppress_outputs():
        self.model = load_model(self.args)

        [
            self.args["atom_templates"],
            self.args["bond_templates"],
            self.args["template_infos"],
        ] = load_templates(self.args)

    def get_parameters(self):
        return self.model.parameters()

    def _mols_to_batch(self, mols: List[Molecule]) -> Any:
        from dgllife.utils import smiles_to_bigraph
        from local_retro.scripts.utils import collate_molgraphs_test

        graphs = [
            smiles_to_bigraph(
                mol.smiles,
                node_featurizer=self.args["node_featurizer"],
                edge_featurizer=self.args["edge_featurizer"],
                add_self_loop=True,
                canonical_atom_order=False,
            )
            for mol in mols
        ]

        return collate_molgraphs_test([(None, graph, None) for graph in graphs])[1]

    def _build_batch_predictions(
        self, batch, num_results: int, inputs: List[Molecule], batch_atom_logits, batch_bond_logits
    ) -> List[Sequence[SingleProductReaction]]:
        #from local_retro.scripts.Decode_predictions import get_k_predictions
        from local_retro.scripts.get_edit import combined_edit, get_bg_partition

        graphs, nodes_sep, edges_sep = get_bg_partition(batch)
        start_node = 0
        start_edge = 0

        self.args["top_k"] = num_results
        self.args["raw_predictions"] = []

        for input, graph, end_node, end_edge in zip(inputs, graphs, nodes_sep, edges_sep):
            pred_types, pred_sites, pred_scores = combined_edit(
                graph,
                batch_atom_logits[start_node:end_node],
                batch_bond_logits[start_edge:end_edge],
                num_results,
            )
            start_node, start_edge = end_node, end_edge

            raw_predictions = [
                f"({pred_types[i]}, {pred_sites[i][0]}, {pred_sites[i][1]}, {pred_scores[i]:.3f})"
                for i in range(num_results)
            ]

            self.args["raw_predictions"].append([input.smiles] + raw_predictions)

        batch_predictions = []
        for idx, input in enumerate(inputs):
            try:
                predictions = get_k_predictions(test_id=idx, args=self.args)[1]
                raw_str_results = predictions[0] if not self.args['rxn_class_given'] else predictions[1]
            except RuntimeError:
                # In very rare cases we may get `rdkit` errors.
                raw_str_results = []

            # We have to `eval` the predictions as they come rendered into strings. Second tuple
            # component is empirically (on USPTO-50K test set) in [0, 1], resembling a probability,
            # but does not sum up to 1.0 (usually to something in [0.5, 2.0]).
            raw_results = [eval(str_result) for str_result in raw_str_results]

            if raw_results:
                raw_outputs, probabilities = zip(*raw_results)
            else:
                raw_outputs = probabilities = []

            batch_predictions.append(
                process_raw_smiles_outputs_backwards(
                    input=input,
                    output_list=raw_outputs,
                    metadata_list=[{"probability": probability} for probability in probabilities],
                )
            )

        return batch_predictions

    # def __call__(self, inputs: List[Molecule], num_results: int, reaction_type: int = None) -> List[Sequence[SingleProductReaction]]:
    #     if reaction_type is None:
    #         return self._get_reactions(inputs, num_results)
    #     else:
    #         return self._get_reactions(inputs, num_results, reaction_type)

    def __call__(
        self, inputs: list[InputType], num_results: Optional[int] = None, reaction_types: int = None
    ) -> list[Sequence[ReactionType]]:
        """Given a batch of inputs to the reaction model, return a batch of results.

        Args:
            inputs: Batch of inputs to the reaction model, each either a molecule or a set of
                molecules, depending on directionality.
            num_results: Number of results to return for each input in the batch. Many models may
                only be able to produce a finite number of candidate outputs, thus the returned
                lists are allowed to be shorter than `num_results`. If not provided, the default
                number of results will be used.
        """

        # Step 0: set num_results to default if not provided
        num_results = num_results or self.default_num_results

        # Step 1: call underlying model for all inputs not in the cache,
        # and add them to the cache
        inputs_not_in_cache = list({inp for inp in inputs if (inp, num_results) not in self._cache})
        if len(inputs_not_in_cache) > 0:
            new_rxns = self._get_reactions(inputs=inputs_not_in_cache, num_results=num_results, reaction_types=reaction_types)
            assert len(new_rxns) == len(inputs_not_in_cache)
            for inp, rxns in zip(inputs_not_in_cache, new_rxns):
                self._cache[(inp, num_results)] = self.filter_reactions(rxns)

        # Step 2: all reactions should now be in the cache,
        # so the output can just be assembled from there.
        # Clear the cache if use_cache=False
        output = [self._cache[(inp, num_results)] for inp in inputs]
        if not self._use_cache:
            self._cache.clear()

        # Step 3: increment counts
        self._num_cache_misses += len(inputs_not_in_cache)
        self._num_cache_hits += len(inputs) - len(inputs_not_in_cache)

        return output

    def _get_reactions(
        self, inputs: List[Molecule], num_results: int, reaction_types: int = None
    ) -> List[Sequence[SingleProductReaction]]:
        import torch
        from local_retro.scripts.utils import predict

        batch = self._mols_to_batch(inputs)
        batch_atom_logits, batch_bond_logits, _ = predict(self.args, self.model, batch)

        batch_atom_logits = torch.nn.Softmax(dim=1)(batch_atom_logits)
        batch_bond_logits = torch.nn.Softmax(dim=1)(batch_bond_logits)
        self.args['rxn_class_given'] = True if reaction_types is not None else False
        self.args['test_rxn_class'] = reaction_types

        return self._build_batch_predictions(
            batch, num_results, inputs, batch_atom_logits, batch_bond_logits
        )