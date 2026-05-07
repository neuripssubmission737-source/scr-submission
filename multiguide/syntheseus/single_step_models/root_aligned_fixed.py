import time
import torch
import random
import warnings
import os
import multiprocessing
from collections import defaultdict
from functools import partial
import sys
from collections.abc import Collection
from typing import Generic, Iterable, Iterator, TypeVar
from typing import List, Optional, Sequence, Any
import torch.nn.functional as F
from syntheseus.reaction_prediction.inference import RootAlignedModel
from syntheseus.reaction_prediction.utils.inference import (
    get_unique_file_in_dir,
)
from syntheseus import Molecule
from syntheseus.interface.models import (
    BackwardReactionModel,
    ForwardReactionModel,
    InputType,
    ReactionModel,
    ReactionType,
)
from syntheseus.interface.reaction import (
    Reaction,
    ReactionMetaData,
    SingleProductReaction,
)
from syntheseus.interface.reaction import SingleProductReaction
from syntheseus.interface.molecule import Molecule, SMILES_SEPARATOR
from syntheseus.reaction_prediction.utils.inference import (
    get_unique_file_in_dir
)
# mypy-compatible import recommended here:
# https://mypy.readthedocs.io/en/stable/runtime_troubles.html#using-new-additions-to-the-typing-module
if sys.version_info >= (3, 8):
    from typing import Protocol
else:
    from typing_extensions import Protocol

from rdkit import Chem
from multiguide.helpers import PROJECT_ROOT
from multiguide.onmt.guided_translator import build_classifier_guided_translator
#from multiguide.training.helpers import set_product_classifier
from multiguide.dataset.helpers import turn_seq_to_ids, compare_reactant_smiles, get_vocab_from_trained_model
from multiguide.dataset.helpers import get_tanimoto, class_to_idx, get_rxn_insight_info
from multiguide.evaluation.aggregates import score_and_rank_predictions_like_rsmiles
import pandas as pd

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Comparable(Protocol):
    def __lt__(self, __other) -> bool:
        ...

ElementT = TypeVar("ElementT", bound=Comparable)

class Bag(Collection, Generic[ElementT]):
    """Class representing a frozen multi-set (i.e. set where elements are allowed to repeat).

    The bag elements are internally stored as a sorted tuple for simplicity, thus lookup time is
    linear in terms of the size of the bag.
    """

    def __init__(self, values: Iterable[ElementT], sort_values: bool = True) -> None:
        if sort_values:
            self._values = tuple(sorted(values))
        else:
            self._values = tuple(values)  

    def __iter__(self) -> Iterator:
        return iter(self._values)

    def __contains__(self, element) -> bool:
        return element in self._values

    def __eq__(self, other) -> bool:
        if isinstance(other, Bag):
            return self._values == other._values
        else:
            return False

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return repr(self._values)

    def __hash__(self) -> int:
        return hash(self._values)

def molecule_bag_from_smiles_strict(smiles: str, canonicalize_product=True) -> Bag[Molecule]:
    '''
        Strictly parse the SMILES string into a molecule bag. Overriding the original implementation from syntheseus.
    '''
    return Bag([Molecule(component, canonicalize=canonicalize_product) for component in smiles.split(SMILES_SEPARATOR)], sort_values=canonicalize_product)

def molecule_bag_from_smiles(smiles: str, canonicalize_product=True) -> Optional[Bag[Molecule]]:
    '''
        Parse the SMILES string into a molecule bag. If the SMILES string is invalid, return None. Overriding the original implementation from syntheseus.
    '''
    try:
        return molecule_bag_from_smiles_strict(smiles, canonicalize_product=canonicalize_product)
    except ValueError:
        # If any of the components ends up invalid we return `None` instead.
        return None

def process_raw_smiles_outputs_backwards(
    input: Molecule, output_list: List[str], metadata_list: List[ReactionMetaData], canonicalize_product=True
) -> Sequence[SingleProductReaction]:
    """Convert raw SMILES outputs into a list of `SingleProductReaction` objects.

    Args:
        input: Model input.
        output_list: Raw SMILES outputs (including potentially invalid ones).
        metadata_list: Additional metadata to attach to the predictions (e.g. probability).
        canonicalize_product: Whether to canonicalize the product.

    Returns:
        A list of `SingleProductReaction`s; may be shorter than `outputs` if some of the raw
        SMILES could not be parsed into valid reactant bags.
    """
    predictions: List[SingleProductReaction] = []

    for raw_output, metadata in zip(output_list, metadata_list):
        reactants = molecule_bag_from_smiles(raw_output, canonicalize_product=canonicalize_product)

        # Only consider the prediction if the SMILES can be parsed.
        if reactants is not None:
            predictions.append(
                SingleProductReaction(product=input, reactants=reactants, metadata=metadata)
            )
    return predictions

def patched_canonicalize(smiles, return_max_frag=True, synthon=None, canonicalize_product=True):
    #print(f'smiles in patched_canonicalize: {smiles}')
    if '<' in smiles or '>' in smiles:
        print(f'Found < or > in smiles: {smiles}')
    mol = Chem.MolFromSmiles(smiles, sanitize=not synthon)
    # # Remove dative bonds by converting them back to single bonds
    if mol is not None:
        for bond in mol.GetBonds():
            if bond.GetBondType() == Chem.BondType.DATIVE:
                bond.SetBondType(Chem.BondType.SINGLE)
        [atom.ClearProp('molAtomMapNumber') for atom in mol.GetAtoms() if atom.HasProp('molAtomMapNumber')]
        try:
            # try to canonicalize even if we dont want to save the canonical form, because it catches non-canonicalizable smiles
            smi = Chem.MolToSmiles(mol, isomericSmiles=True)
            # if smiles == 'O=C(O)CO(NC(=O)NCc1cccc2ccccc12)C(=O)OCc1ccccc1' or smi == 'O=C(O)CO(NC(=O)NCc1cccc2ccccc12)C(=O)OCc1ccccc1':
            #     print(f'smi: {smi}')
            if not canonicalize_product:
                smi = smiles
        except:
            if return_max_frag:
                return '',''
            else:
                return ''
        if return_max_frag:
            sub_smi = smi.split(".")
            sub_mol = [Chem.MolFromSmiles(smiles, sanitize=not synthon) for smiles in sub_smi]
            sub_mol_size = [(sub_smi[i], len(m.GetAtoms())) for i, m in enumerate(sub_mol) if m is not None]
            if len(sub_mol_size) > 0:
                if smi == 'O=C(O)CO(NC(=O)NCc1cccc2ccccc12)C(=O)OCc1ccccc1':
                    print(f'smi: {smi}')
                    print(f'sub_mol_size: {sub_mol_size}, sub_smi: {sub_smi}')
                # print(f'=== smi returned from patched_canonicalize {smi}')
                # print(f'=== sub_mol_size: {sub_mol_size}')
                # print(f'=== sub_smi: {sub_smi}')
                return smi, patched_canonicalize(sorted(sub_mol_size,key=lambda x:x[1],reverse=True)[0][0], return_max_frag=False, synthon=synthon, canonicalize_product=canonicalize_product)
            else:
                if smi == 'O=C(O)CO(NC(=O)NCc1cccc2ccccc12)C(=O)OCc1ccccc1':
                    print(f'smi: {smi}')
                    print(f'sub_mol_size: {sub_mol_size}, sub_smi: {sub_smi}')
                # print(f'=== smi returned from patched_canonicalize {smi}')
                # print(f'=== sub_mol_size: {sub_mol_size}')
                # print(f'=== sub_smi: {sub_smi}')
                return smi, ''
        else:
            #print(f'=== smi returned from patched_canonicalize {smi}')
            return smi
    else:
        if return_max_frag:
            return '',''
        else:
            return ''

class RootAlignedFixedModel(RootAlignedModel):
    def __init__(
        self, 
        config=None, 
        target_classes=None, 
        conditional_starting_materials=None, 
        conditional_targets=None, 
        product_smiles=None,
        beam_size=None,
        num_augmentations=None,
        *args, 
        **kwargs
    ):
        '''
        This class is a wrapper around the RootAlignedModel class in syntheseus.
        It adds guidance to the model by overriding the translator.
        '''
        print(f'num_augmentations: {num_augmentations}')
        super().__init__(num_augmentations=num_augmentations, *args, **kwargs)
        # HACK: using the same code as in syntheseus's RootAlignedModel to obtain the opt for onmt's translator
        self.config = config
        self.load_opt()
        self.node_depth = None
        self.reaction_types = None
        self.conditional_starting_materials = conditional_starting_materials
        self.conditional_targets = conditional_targets
        self.canonicalize_product = self.config.classifier_guidance.canonicalize_product
        print(f'canonicalize_product: {self.canonicalize_product}')
        self.vocab = get_vocab_from_trained_model(self.config.classifier_guidance.onmt_checkpoint_path)
        # NOTE: actually there seems to be a bug in syntheseus's RootAlignedModel
        # the score.py module does not get opt set properly, so we need to patch it here as a temp fix
        #from root_aligned import score
        from functools import partial
        # Replace the module's function with a partial that includes self.opt
        #score.canonicalize_smiles_clear_map = partial(patched_canonicalize, synthon=False)
       
        # NOTE: we introduce guidance by overriding the translator
        #print(f'======= classifier_guidance_config: {config.classifier_guidance}')
        if config.search.steered: # overrides translator
            self.translator = build_classifier_guided_translator(opt=self.opt,
                                                                 report_score=False,
                                                                 target_classes=target_classes,
                                                                 config=config)

        # NOTE: normally beam_size is set from the opt config, this gives the possibility to override it for ablations
        # and debugging
        if beam_size is not None:
            self.beam_size = beam_size
            self.translator.beam_size = beam_size
            self.translator.n_best = beam_size
        print(f'======= beam_size after rootaligned init : {self.beam_size}')
        print(f'======= beam size in translator: {self.translator.beam_size}')
        # num_augmentations can be overriden in rsmiles directly
        # if num_augmentations is not None:
        #     self.num_augmentations = num_augmentations
            
    def __call__(
        self, inputs: list[InputType], node_depth: list[int] = None, num_results: Optional[int] = None,
        reaction_types: list[int] = None, 
        conditional_starting_materials: list[str] = None,
        conditional_targets: list[str] = None,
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
        self.node_depth = node_depth
        self.reaction_types = reaction_types
        self.conditional_starting_materials = conditional_starting_materials
        self.conditional_targets = conditional_targets
        self.product_smiles = inputs
        #self._assign_class_with_product_classifier_if_applicable(inputs)
        out = super().__call__(inputs, num_results)
        return out
        # # Step 0: set num_results to default if not provided
        # num_results = num_results or self.default_num_results

        # # Step 1: call underlying model for all inputs not in the cache,
        # # and add them to the cache
        # inputs_not_in_cache = list({inp for inp in inputs if (inp, num_results) not in self._cache})
        # if len(inputs_not_in_cache) > 0:
        #     new_rxns = self._get_reactions(inputs=inputs_not_in_cache, num_results=num_results)
        #     assert len(new_rxns) == len(inputs_not_in_cache)
        #     for inp, rxns in zip(inputs_not_in_cache, new_rxns):
        #         self._cache[(inp, num_results)] = self.filter_reactions(rxns)

        # # Step 2: all reactions should now be in the cache,
        # # so the output can just be assembled from there.
        # # Clear the cache if use_cache=False
        # output = [self._cache[(inp, num_results)] for inp in inputs]
        # if not self._use_cache:
        #     self._cache.clear()

        # # Step 3: increment counts
        # self._num_cache_misses += len(inputs_not_in_cache)
        # self._num_cache_hits += len(inputs) - len(inputs_not_in_cache)

        # return output
    
    def _assign_class_with_product_classifier_if_applicable(self, inputs):
        if not self.config.classifier_guidance.as_regression and self.config.classifier_guidance.with_product_classifier:
            # init the product classifier
            assert len(inputs) == 1, 'Product classifier only supports one input'
            product_classifier = set_product_classifier(self.config)
            product_classifier.eval()
            with torch.no_grad():
                product_classifier.to(device)
                input_ids = turn_seq_to_ids(self.config, inputs[0].smiles)
                input_ids = input_ids.unsqueeze(0).to(device)
                classifier_scores = product_classifier(input_ids)
                confidence, output = F.softmax(classifier_scores, dim=1).max(dim=1)

            # run the product classifier on the target product
            # return the class with the highest confidence
            # check how often this function is called (should be once per product)
            return output

    def _get_reactions(
        self, inputs: List[Molecule], num_results: int
    ):
        '''
        This function is a wrapper around the _get_reactions function in syntheseus's RootAlignedModel.
        It adds guidance to the model by using the translator.
        '''
        start_time = time.time()
        self.translator.model.generator.node_depth = self.node_depth
        # if self.reaction_types is not None:
        #     self.translator.model.generator.reaction_types = self.reaction_types.repeat_interleave(self.num_augmentations)
        # else:
        #     self.translator.model.generator.reaction_types = None
        self.translator.model.generator.min_scales = torch.full((self.num_augmentations, self.translator.max_length), -1.0, device=device)
        self.translator.model.generator.max_scales = torch.full((self.num_augmentations, self.translator.max_length), -1.0, device=device)
        self.translator.model.generator.immediate_target = inputs[0].smiles
        self.translator.model.generator.keep_using_condition = True
        # add product predictor here
        print(f'======= device: {device}')
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device=device)
        if getattr(self.config.classifier_guidance, 'lookahead_enabled', False):
            cfg = self.config.classifier_guidance
            print(f"[Lookahead] ENABLED — candidate_scales={list(cfg.lookahead_candidate_scales)}, "
                  f"n_explore={cfg.lookahead_n_explore}, explore_aug={cfg.lookahead_explore_num_augmentations}, "
                  f"scoring_function={cfg.lookahead_scoring_function}")
            reactions = self._get_reactions_with_lookahead(inputs, num_results)
        else:
            reactions = self._get_reactions_original(inputs, num_results)
        print(f'======= _get_reactions time: {time.time() - start_time} seconds')
        if device.type == 'cuda':
            peak_mb = torch.cuda.max_memory_allocated(device=device) / 1024**2
            total_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
            print(f"\n=== PEAK MEMORY FOR ONE PRODUCT ===")
            print(f"Peak: {peak_mb:.0f}MB / {total_mb:.0f}MB ({100*peak_mb/total_mb:.1f}%)")
            print(f"Estimated batch size: {int(0.8 * total_mb / peak_mb)} products")
        if len(reactions) > 0 and len(reactions[0]) > 0:
            print(f'First result (out of {len(reactions[0])}): {reactions[0][0].reactants}')
        else:
            print(f'No reactions found')
        return reactions

    def _get_reactions_original(
        self, inputs, num_results: int, random_augmentation=False
    ) -> List[Sequence[SingleProductReaction]]:
        # Step 1: Perform data augmentation.
        batch_size = len(inputs)
        if self.canonicalize_product:
            assert self.num_augmentations>1, 'You can only turn off canonicalization of product when num_augmentations is greater than 1.'
        assert num_results<=self.beam_size*self.num_augmentations, 'num_results must be less than or equal to beam_size * num_augmentations, i.e. need to produce enough samples to take num_results from.'
        print(f'num_results={num_results}, beam_size={self.beam_size}, num_augmentations={self.num_augmentations}, self.canonicalize_product={self.canonicalize_product}')
        augmented_inputs = []
        augmented_reaction_types = []
        if random_augmentation:
            assert 'random_augmentation not in use'
            for input in inputs:
                augmented_inputs.append(input)
                for i in range(self.num_augmentations - 1):
                    randomized_smi = Chem.MolToSmiles(input.rdkit_mol, doRandom=True)
                    randomized_mol = Molecule(smiles=randomized_smi, canonicalize=False)
                    augmented_inputs.append(randomized_mol)
        else:
            from root_aligned.preprocessing.generate_PtoR_data import clear_map_canonical_smiles
            for input_idx, input in enumerate(inputs):
                product_atom_map_numbers = [i + 1 for i in range(input.rdkit_mol.GetNumAtoms())]
                max_times = len(product_atom_map_numbers)
                product_roots = [-1]
                times = min(self.num_augmentations, max_times)
                if times < self.num_augmentations:  # times = max_times
                    product_roots.extend(product_atom_map_numbers)
                    product_roots.extend(
                        random.choices(product_roots, k=self.num_augmentations - len(product_roots))
                    )
                else:  # times = num_augmentations
                    while len(product_roots) < times:
                        product_roots.append(random.sample(product_atom_map_numbers, 1)[0])
                        if product_roots[-1] in product_roots[:-1]:
                            product_roots.pop()
                times = len(product_roots)
                assert (times == self.num_augmentations)
                for k in range(times):
                    pro_root_atom_map = product_roots[k]
                    pro_root = pro_root_atom_map - 1
                    if pro_root_atom_map <= 0:
                        pro_root = -1
                    if self.canonicalize_product:
                        pro_smi = clear_map_canonical_smiles(
                            input.smiles, canonical=True, root=pro_root
                        )
                    else:
                        pro_smi = input.smiles
                    randomized_mol = Molecule(smiles=pro_smi, canonicalize=False)
                    augmented_inputs.append(randomized_mol)
                    if self.reaction_types is not None:
                        augmented_reaction_types.append(self.reaction_types[input_idx].unsqueeze(0))
                    else:
                        augmented_reaction_types.append(torch.tensor([-1], device=device))
        assert len(augmented_inputs) == len(inputs) * self.num_augmentations
        print(f'len(augmented_inputs)={len(augmented_inputs)}')
        # Step 2: Map from `Molecule`s to SMILES bytes to align with `root_aligned/OpenNMT.py`.
        augmented_batch = self._mols_to_batch(augmented_inputs)
        augmented_products = [input.smiles for input in augmented_inputs]
        self.translator.augmented_products = augmented_products
        # Tokenize products for reaction_type guidance (uses '>' prefix as separator).
        augmented_product_smis = ['>'+m for m in augmented_products]
        augmented_product_ids_list = [turn_seq_to_ids(
            p,
            onmt_checkpoint_path=self.config.classifier_guidance.onmt_checkpoint_path,
            use_unk=True
        ) for p in augmented_product_smis]
        augmented_product_ids = torch.nn.utils.rnn.pad_sequence(
            augmented_product_ids_list,
            batch_first=True,
            padding_value=self.vocab.index('<blank>')
        )
        assert augmented_product_ids.shape[0]==len(augmented_inputs), f'augmented_product_ids.shape[0]={augmented_product_ids.shape[0]} != len(augmented_inputs)={len(augmented_inputs)}'
        self.translator.model.generator.product_smiles = augmented_product_ids
        self.translator.model.generator.reaction_types = torch.cat(augmented_reaction_types, dim=0)
        # For tanimoto guidance (standalone or as part of the combined
        # tanimoto_and_reaction_type property): build per-augmentation suffix
        # tensors of the form
        #   <unk> + product_tokens + <unk> + conditional_tokens
        # so that _evaluate_with_classifier* can concatenate them after the
        # partial reactant to reproduce the training format:
        #   partial_reactant + <unk> + product + <unk> + conditional_precursor
        needs_tanimoto_suffix = (
            self.config.classifier_guidance.name == 'similarity'
            or self.config.classifier_guidance.property == 'tanimoto_and_reaction_type'
        )
        if needs_tanimoto_suffix and self.conditional_starting_materials is not None:
            blank_idx = self.vocab.index('<blank>')
            unk_idx = self.vocab.index('<unk>')
            unk_tensor = torch.tensor([unk_idx], device=device)
            tanimoto_suffix_list = []
            for aug_idx, product_smi in enumerate(augmented_products):
                # Each augmented entry maps back to one original input molecule.
                original_idx = aug_idx // self.num_augmentations
                cond_smi = self.conditional_starting_materials[original_idx]
                prod_ids = turn_seq_to_ids(
                    product_smi,
                    onmt_checkpoint_path=self.config.classifier_guidance.onmt_checkpoint_path,
                    use_unk=True
                )
                cond_ids = turn_seq_to_ids(
                    cond_smi,
                    onmt_checkpoint_path=self.config.classifier_guidance.onmt_checkpoint_path,
                    use_unk=True
                )
                if prod_ids is None or cond_ids is None:
                    print(f'Warning: could not tokenize product {product_smi!r} or conditional {cond_smi!r}; using empty suffix.')
                    tanimoto_suffix_list.append(torch.tensor([], dtype=torch.long, device=device))
                else:
                    suffix = torch.cat([unk_tensor, prod_ids, unk_tensor, cond_ids])
                    tanimoto_suffix_list.append(suffix)
            tanimoto_suffix_ids = torch.nn.utils.rnn.pad_sequence(
                tanimoto_suffix_list, batch_first=True, padding_value=blank_idx
            ).to(device)
            assert tanimoto_suffix_ids.shape[0] == len(augmented_inputs), \
                f"suffix rows {tanimoto_suffix_ids.shape[0]} != augmented_inputs {len(augmented_inputs)}"
            self.translator.model.generator.conditional_starting_materials = tanimoto_suffix_ids
            print(f'======= tanimoto_suffix_ids.shape: {tanimoto_suffix_ids.shape}')
        # Step 3: Translate.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="__floordiv__ is deprecated")
            _, augmented_predictions = self.translator.translate(
                src=augmented_batch,
                src_feats=defaultdict(list),
                tgt=None,
                batch_size=100000, # 2048, 4096, 8192, 16384
                batch_type="tokens", # tokens
                attn_debug=False,
                align_debug=False,
            )  # shape: `[data_size x augmentation_size, beam_size]`
        # Step 4: Unravel and canonicalize.
        lines = []  # shape: `[data_size x augmentation_size x beam_size]`
        for i in range(len(augmented_predictions)):
            for j in range(len(augmented_predictions[i])):
                lines.append(augmented_predictions[i][j].replace(" ", ""))
        raw_predictions = []
        pool = multiprocessing.Pool(multiprocessing.cpu_count())
        # NOTE: modified to add synthon False
        # NOTE: this is where the non parsable smiles are removed
        canonicalize_func = partial(patched_canonicalize, synthon=False, canonicalize_product=self.canonicalize_product)
        print(f'======= canonicalize_func: {canonicalize_func}')
        raw_predictions = pool.map(
            func=canonicalize_func, iterable=lines
        )  # Canonicalize reactants and modify illegal reactants into empty strings.
        pool.close()
        pool.join()
        # From `[data_size x augmentation_size x beam_size]` to `[data_size, augmentation_size, beam_size]`.
        predictions: List[List[Any]] = [
            [[] for _ in range(self.num_augmentations)] for _ in range(len(inputs))
        ]
        for i, prediction in enumerate(raw_predictions):
            predictions[i // (self.beam_size * self.num_augmentations)][
                i % (self.beam_size * self.num_augmentations) // self.beam_size
            ].append(prediction) 
        # Step 5: Rank legal reactants from all augmentations and beams.
        ranked_results = []  
        ranked_scores = []
        from root_aligned.score import compute_rank
        assert len(predictions)==batch_size, f'len(predictions)={len(predictions)} != batch_size={batch_size}'
        assert len(predictions[0])==self.num_augmentations, f'len(predictions[0])={len(predictions[0])} != self.num_augmentations={self.num_augmentations}'
        assert len(predictions[0][0])==self.beam_size, f'len(predictions[0][0])={len(predictions[0][0])} != self.beam_size={self.beam_size}'
        print(f'len(predictions)={len(predictions)}')
        print(f'len(predictions[0])={len(predictions[0])}')
        print(f'predictions[0][0]: {len(predictions[0][0])}')
        for i, prediction in enumerate(predictions):
            # NOTE: and compute rank is where the deduplication is done
            rank, _ = compute_rank(prediction)
            print(f'rank: {len(rank)} for prediction #: {i}')
            rank = list(zip(rank.keys(), rank.values())) # shape: [augmentation_size x beam_size]
            rank.sort(key=lambda x: x[1], reverse=True)
            rank = rank[:num_results]  # Truncate to `num_results` results.
            ranked_results.append([item[0][0] for item in rank])  # Output reactant SMILES.
            ranked_scores.append([item[1] for item in rank])  # Output scores used for ranking.
        # print if ground truth reactants are in the ranked results + their rank
        if self.config.classifier_guidance.debug_print_ground_truth_reactants:
            for input, outputs, scores in zip(inputs, ranked_results, ranked_scores):
                ground_truth_reactants = input.metadata['ground_truth_reactants']
                if ground_truth_reactants is None:
                    continue
                starting_material = input.metadata['target_conditional_sm']
                ground_truth_in_output = [(output, index) for index, output in enumerate(outputs) if compare_reactant_smiles(ground_truth_reactants, output)]
                #ground_truth_in_output = [(output, index, get_tanimoto(starting_material, output)) for index, output in enumerate(outputs) if compare_reactant_smiles(starting_material, output)]
                if len(ground_truth_in_output) > 0:
                    index = ground_truth_in_output[0][1]
                
            ranked_results_with_tanimoto = []
            for input, outputs, scores in zip(inputs, ranked_results, ranked_scores):
                starting_material = input.metadata['target_conditional_sm']
                ground_truth_in_output = []
                for index, output in enumerate(outputs):
                    reactants_with_tanimoto = []
                    for r_index, r in enumerate(output.split('.')):
                        tanimoto = get_tanimoto(starting_material, r)
                        reactants_with_tanimoto.append((r, r_index, tanimoto))
                    reactants_with_tanimoto.sort(key=lambda x: x[2], reverse=True)
                    ground_truth_in_output.append((reactants_with_tanimoto, index))
                ground_truth_in_output.sort(key=lambda x: x[0][0][2], reverse=True)
                ranked_results_with_tanimoto.append(ground_truth_in_output)
            print(f'======= ranked_results_with_tanimoto: {ranked_results_with_tanimoto}')

            # compute the reaction type of each output
            # results_with_reaction_type = []
            # total_matches = 0
            # idx_of_first_match = -1
            # for input, outputs, scores in zip(inputs, ranked_results, ranked_scores):
            #     for idx, output in enumerate(outputs):
            #         reaction = output + '>>' + input.smiles
            #         reaction_info = get_rxn_insight_info(reaction)
            #         if reaction_info is not None:
            #             reaction_type = class_to_idx[reaction_info['CLASS']]
            #         else:
            #             reaction_type = -1
            #         #results_with_reaction_type.append((output, reaction_type))
            #         print(f'output: {output}, reaction_type: {reaction_type}')
            #         total_matches += (reaction_type==2)
            #         if reaction_type==2 and idx_of_first_match==-1:
            #             idx_of_first_match = idx
            # print(f'total matches: {total_matches}')
            # print(f'ratio: {total_matches / len(outputs)}')
            # print(f'idx of first match: {idx_of_first_match}'
            #print(f'======= ranked_results: {ranked_results}')
            #print(f'ground truth reactants: {[input.metadata["ground_truth_reactants"] for input in inputs]}')
            #exit()
        return [
            process_raw_smiles_outputs_backwards(
                input, outputs, self._build_kwargs_from_scores(scores), canonicalize_product=self.canonicalize_product
            )
            for input, outputs, scores in zip(inputs, ranked_results, ranked_scores)
        ]
        
    def _reset_generator_state(self, num_augmentations):
        """Reset generator state before each _get_reactions_original call in the lookahead loop."""
        print(f"[Lookahead] Resetting generator state with num_augmentations={num_augmentations}")
        gen = self.translator.model.generator
        gen.step_index = 0
        gen.keep_using_condition = True
        gen.stop_guidance = False
        gen.min_scales = torch.full(
            (num_augmentations, self.translator.max_length), -1.0, device=device
        )
        gen.max_scales = torch.full(
            (num_augmentations, self.translator.max_length), -1.0, device=device
        )

    def _score_reactions_for_lookahead(self, reactions, inputs):
        """Compute mean property satisfaction score for generated reactions.

        Args:
            reactions: List of lists of SingleProductReaction (one list per input).
            inputs: List of Molecule inputs.
        Returns:
            float: Mean score across all reactions.
        """
        cfg = self.config.classifier_guidance
        scoring_fn = cfg.lookahead_scoring_function
        if scoring_fn == "auto":
            scoring_fn = "tanimoto" if cfg.name == "similarity" else "reaction_type"

        n_total_rxns = sum(len(r) for r in reactions)
        print(f"[Lookahead] Scoring {n_total_rxns} reactions with scoring_fn='{scoring_fn}'")

        scores = []
        if scoring_fn == "tanimoto":
            for input_idx, (input_mol, rxn_list) in enumerate(zip(inputs, reactions)):
                cond_smi = self.conditional_starting_materials[input_idx] if self.conditional_starting_materials else None
                if cond_smi is None:
                    continue
                input_scores = []
                for rxn in rxn_list:
                    reactant_smiles = [m.smiles for m in rxn.reactants]
                    max_tan = max(
                        (get_tanimoto(cond_smi, r) for r in reactant_smiles),
                        default=0.0
                    )
                    input_scores.append(max(max_tan, 0.0))
                scores.extend(input_scores)
                print(f"[Lookahead]   input_idx={input_idx}, n_reactions={len(rxn_list)}, "
                      f"scores={[f'{s:.3f}' for s in input_scores]}")
        elif scoring_fn == "reaction_type":
            for input_idx, (input_mol, rxn_list) in enumerate(zip(inputs, reactions)):
                target_class = self.reaction_types[input_idx].item() if self.reaction_types is not None else -1
                if target_class < 0:
                    continue
                input_scores = []
                for rxn in rxn_list:
                    reactant_smiles = ".".join(m.smiles for m in rxn.reactants)
                    reaction_smi = reactant_smiles + ">>" + input_mol.smiles
                    info = get_rxn_insight_info(reaction_smi)
                    if info is not None and "CLASS" in info:
                        pred_class = class_to_idx.get(info["CLASS"], -1)
                        input_scores.append(1.0 if pred_class == target_class else 0.0)
                    else:
                        input_scores.append(0.0)
                scores.extend(input_scores)
                print(f"[Lookahead]   input_idx={input_idx}, n_reactions={len(rxn_list)}, "
                      f"scores={[f'{s:.3f}' for s in input_scores]}")

        mean_score = sum(scores) / len(scores) if scores else 0.0
        print(f"[Lookahead]   Mean score: {mean_score:.4f} (from {len(scores)} reactions)")
        return mean_score

    def _combine_and_rank_reactions(self, all_explore, exploit_reactions, best_scale, inputs, num_results):
        """Combine exploration and exploitation reactions using weighted ranking.

        Args:
            all_explore: dict mapping scale -> List[Sequence[SingleProductReaction]]
            exploit_reactions: List[Sequence[SingleProductReaction]] from exploitation phase
            best_scale: The selected best guidance scale
            inputs: List of Molecule inputs
            num_results: Number of results to return
        Returns:
            List[Sequence[SingleProductReaction]]
        """
        all_results = []
        for input_idx, input_mol in enumerate(inputs):
            samples_list = []
            experiment_names = []
            experiment_weights = {}
            # Map SMILES -> SingleProductReaction for lookup after ranking
            smiles_to_rxn = {}

            for scale, rxn_lists in all_explore.items():
                rxn_list = rxn_lists[input_idx] if input_idx < len(rxn_lists) else []
                preds = []
                for rxn in rxn_list:
                    # Canonical sorted SMILES for deduplication
                    components = sorted(m.smiles for m in rxn.reactants)
                    smi = ".".join(components)
                    preds.append(smi)
                    smiles_to_rxn[smi] = rxn
                if preds:
                    # Deduplicate within this experiment while preserving rank order
                    seen = set()
                    unique_preds = []
                    for p in preds:
                        if p not in seen:
                            seen.add(p)
                            unique_preds.append(p)
                    df = pd.DataFrame({"reactant_predictions": unique_preds})
                    samples_list.append(df)
                    exp_name = f"explore_{scale}"
                    experiment_names.append(exp_name)
                    if scale == best_scale:
                        experiment_weights[exp_name] = 1.5
                    else:
                        experiment_weights[exp_name] = 1.0

            # Exploitation results
            exploit_list = exploit_reactions[input_idx] if input_idx < len(exploit_reactions) else []
            if exploit_list:
                preds = []
                for rxn in exploit_list:
                    components = sorted(m.smiles for m in rxn.reactants)
                    smi = ".".join(components)
                    preds.append(smi)
                    smiles_to_rxn[smi] = rxn
                seen = set()
                unique_preds = []
                for p in preds:
                    if p not in seen:
                        seen.add(p)
                        unique_preds.append(p)
                df = pd.DataFrame({"reactant_predictions": unique_preds})
                samples_list.append(df)
                exp_name = f"exploit_{best_scale}"
                experiment_names.append(exp_name)
                experiment_weights[exp_name] = 2.0

            print(f"[Lookahead] Combine input_idx={input_idx}: "
                  f"n_experiments={len(experiment_names)}, names={experiment_names}, "
                  f"weights={experiment_weights}")

            if not samples_list:
                all_results.append([])
                continue

            ranked_df = score_and_rank_predictions_like_rsmiles(
                samples_list=samples_list,
                experiment_names=experiment_names,
                experiment_weights=experiment_weights,
                prediction_col="reactant_predictions",
            )

            # Map back to SingleProductReaction objects
            ranked_rxns = []
            for _, row in ranked_df.iterrows():
                smi = row["reactant_predictions"]
                if smi in smiles_to_rxn:
                    ranked_rxns.append(smiles_to_rxn[smi])
                if len(ranked_rxns) >= num_results:
                    break
            all_results.append(ranked_rxns)

        print(f"[Lookahead] Final ranked counts: {[len(r) for r in all_results]}")
        return all_results

    def _get_reactions_with_lookahead(self, inputs, num_results):
        """Lookahead parameter selection (Algorithm 2).

        Try multiple candidate guidance scales on small exploration batches,
        score the results, pick the best scale, then generate remaining samples
        with that optimal scale.
        """
        cfg = self.config.classifier_guidance
        candidate_scales = list(cfg.lookahead_candidate_scales)
        n_explore = cfg.lookahead_n_explore
        explore_aug = cfg.lookahead_explore_num_augmentations
        m = len(candidate_scales)
        n_exploit = num_results - m * n_explore

        print(f"[Lookahead] === _get_reactions_with_lookahead START ===")
        print(f"[Lookahead] candidate_scales={candidate_scales}, n_explore={n_explore}, "
              f"explore_aug={explore_aug}, n_exploit={n_exploit}, num_results={num_results}, "
              f"original_guidance_scale={self.translator.model.generator.guidance_scale}")

        if n_exploit < 0:
            warnings.warn(
                f"Lookahead budget too small: num_results={num_results} < "
                f"{m}*{n_explore}={m * n_explore} exploration samples. "
                f"Falling back to default generation."
            )
            return self._get_reactions_original(inputs, num_results)

        # Cap n_explore at what _get_reactions_original can produce
        max_explore = explore_aug * self.beam_size
        if n_explore > max_explore:
            warnings.warn(
                f"Capping lookahead_n_explore from {n_explore} to {max_explore} "
                f"(explore_aug={explore_aug} * beam_size={self.beam_size})"
            )
            n_explore = max_explore

        original_guidance_scale = self.translator.model.generator.guidance_scale
        original_num_augmentations = self.num_augmentations

        # === EXPLORATION PHASE ===
        all_explore_reactions = {}
        scale_scores = {}
        for scale in candidate_scales:
            print(f"[Lookahead] --- Exploring scale={scale:.2f}, explore_aug={explore_aug}, n_explore={n_explore} ---")
            self.translator.model.generator.guidance_scale = scale
            self.num_augmentations = explore_aug
            self._reset_generator_state(explore_aug)

            explore_reactions = self._get_reactions_original(inputs, n_explore)
            all_explore_reactions[scale] = explore_reactions
            score = self._score_reactions_for_lookahead(explore_reactions, inputs)
            scale_scores[scale] = score
            print(f"[Lookahead] scale={scale:.2f}, score={score:.4f}, "
                  f"n_reactions={sum(len(r) for r in explore_reactions)}")

        # === SELECT BEST (tiebreak: smallest scale) ===
        best_scale = max(candidate_scales, key=lambda s: (scale_scores[s], -s))
        print(f"[Lookahead] Selected best scale: {best_scale:.2f} "
              f"(score={scale_scores[best_scale]:.4f})")

        # === EXPLOITATION PHASE ===
        if n_exploit > 0:
            print(f"[Lookahead] --- Exploitation: best_scale={best_scale:.2f}, "
                  f"n_exploit={n_exploit}, num_augmentations={original_num_augmentations} ---")
            self.translator.model.generator.guidance_scale = best_scale
            self.num_augmentations = original_num_augmentations
            self._reset_generator_state(original_num_augmentations)
            exploit_reactions = self._get_reactions_original(inputs, n_exploit)
            print(f"[Lookahead] Exploitation produced {sum(len(r) for r in exploit_reactions)} reactions")
        else:
            print(f"[Lookahead] Skipping exploitation (n_exploit=0)")
            exploit_reactions = [[] for _ in inputs]

        # === COMBINE + RANK ===
        print(f"[Lookahead] --- Combining and ranking ---")
        combined = self._combine_and_rank_reactions(
            all_explore_reactions, exploit_reactions, best_scale, inputs, num_results
        )
        print(f"[Lookahead] Combined results: {sum(len(r) for r in combined)} total reactions")

        # === RESTORE STATE ===
        self.translator.model.generator.guidance_scale = original_guidance_scale
        self.num_augmentations = original_num_augmentations

        return combined

    def load_opt(self):
        '''
        This function is a wrapper around the load_opt function in syntheseus's RootAlignedModel.
        It loads the opt from the model directory.
        '''
        import torch
        import yaml
        import argparse
        #Parse arguments for calling external functions from `root_aligned/OpenNMT.py`
        config_file_path = get_unique_file_in_dir(self.model_dir, pattern="*.yml")
        print(f'======= config_file_path: {config_file_path}')
        with open(config_file_path, "r") as f:
            opt_from_config = yaml.safe_load(f)
        opt = argparse.Namespace()
        for key, value in opt_from_config.items():
            setattr(opt, key, value)
        opt.models = [get_unique_file_in_dir(self.model_dir, pattern="*.pt")]
        print(f'======= opt.models: {opt.models}')
        opt.output = "/dev/null"
        print(f'========= self.device: {self.device}')
        opt.gpu = -1 if self.device == "cpu" else torch.device(self.device).index
        print(f'========= opt.gpu: {opt.gpu}')
        setattr(opt, "synthon", False)

        self.opt = opt