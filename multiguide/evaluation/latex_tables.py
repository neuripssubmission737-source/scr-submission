'''
    This file contains the functions to print latex tables for the evaluation results.
'''
import os
import re
from typing import List, Dict, Optional
import pandas as pd

from multiguide.helpers import PROJECT_ROOT

def class_analysis_results_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    reaction_types,
    save_table=True,
    highlight_per_group=True,
    caption='Manual synthesis metrics',
    label='tab:manual-synthesis-metrics',
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
    double_column_span=False,
    font_size="footnotesize",
    tabcolsep="3pt",
    reaction_type_display_names=None,
):
    """
    Get latex table for manual synthesis metrics, grouped by reaction type.

    Each reaction type becomes a top-level column group with 3 subcolumns:
      - avg_topk_50 (Top50)
      - avg_class_correct_samples_per_product (Avg. Class)
      - avg_round_trip_correct_samples_per_product (R.Trip)

    Metrics are read from: aggregates[i]['per_class_results'][reaction_type][metric_key]
    """
    # The 3 metrics to display (in order)
    metrics = [
        "avg_class_and_round_trip_correct_samples_per_product",
        "avg_class_correct_samples_per_product",
        "products_with_class_correct_samples",
    ]

    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']

    # Build results with composite keys: "{reaction_type}_{metric}"
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            'method': unique_key,
            'display_name': e['method_name'],
        }
        per_class = agg.get('per_class_results', {})
        for rt in reaction_types:
            rt_data = per_class.get(rt, {})
            for m in metrics:
                composite_key = f"{rt}_{m}"
                updated_agg[composite_key] = rt_data.get(m, 0)

        updated_aggregates.append(updated_agg)

    # Display config
    metric_display_names = {
        "avg_class_and_round_trip_correct_samples_per_product": "Prod. RT",
        "avg_class_correct_samples_per_product": "Avg.",
        "products_with_class_correct_samples": "Prod.",
    }
    metric_display_names_line2 = {
        "avg_class_and_round_trip_correct_samples_per_product": r"($\uparrow$)",
        "avg_class_correct_samples_per_product": r"Class ($\uparrow$)",
        "products_with_class_correct_samples": r"($\uparrow$)",
    }
    bold_best = {
        "avg_class_and_round_trip_correct_samples_per_product": "high",
        "avg_class_correct_samples_per_product": "high",
        "products_with_class_correct_samples": "high",
    }

    reaction_type_display_names = reaction_type_display_names or {
        rt: f"Cls={rt}" for rt in reaction_types
    }

    latex_output_path = os.path.join(latex_output_dir, table_name)

    latex_table = generate_latex_by_class_analysis_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        reaction_types=reaction_types,
        results=updated_aggregates,
        method_names=method_names,
        method_categories=method_categories,
        method_groups=method_groups,
        reaction_type_display_names=reaction_type_display_names,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        caption=caption,
        label=label,
        decimal_places=2,
        highlight_methods=highlight_methods or [r'Rsmiles-'],
        highlight_color=highlight_color,
        highlight_per_group=highlight_per_group,
        use_full_width=use_full_width,
        double_column_span=double_column_span,
        font_size=font_size,
        tabcolsep=tabcolsep,
    )

    if save_table:
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def single_step_results_table_old(
    experiment_info,
    aggregates,
    table_name,
    save_table=True,
    caption='Manual synthesis metrics',
    label='tab:manual-synthesis-metrics',
    highlight_per_group=True,
    highlight_methods=None,
    highlight_color='highlightgreen',
):
    '''
    Get latex table for manual synthesis metrics.
    '''
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        updated_aggregates.append(updated_agg)
    metric_display_names = {
        #'completion_rate': r'Exact',
        'avg_topk_1': r'top-1',
        'avg_topk_3': r'top-3',
        'avg_topk_5': r'top-5',
        'avg_topk_10': r'top-10',
        'avg_topk_50': r'top-50',
        'perc_samples_per_product': r'Unique',
        'percentage_products_with_class_and_round_trip_correct': r'Prod.',
        'percentage_products_with_class_and_name_correct': r'Prod.',
        #'perc_class_and_round_trip_correct_samples_per_product': r'Perc.',
        #'perc_class_and_name_correct_samples_per_product': r'Perc.'
        #'percentage_products_with_class_correct': r'Correct',
        #'avg_tanimoto_to_starting': r'TA',
        # 'products_with_max_tanimoto_to_starting': r'TA',
        #'percentage_products_with_rxn_name_correct': r'Correct',
        #'percentage_products_with_round_trip_correct': r'Correct',
    }
    metric_display_names_line2 = {
        'completion_rate': r'route ($\uparrow$)',
        'avg_topk_1': r'($\uparrow$)',
        'avg_topk_3': r'($\uparrow$)',
        'avg_topk_5': r'($\uparrow$)',
        'avg_topk_10': r'($\uparrow$)',
        'avg_topk_50': r'($\uparrow$)',
        'perc_samples_per_product': r'samples ($\uparrow$)',
        'percentage_products_with_class_and_round_trip_correct': r'R.Trip ($\uparrow$)',
        'percentage_products_with_class_and_name_correct': r'Name ($\uparrow$)',
        'perc_class_and_round_trip_correct_samples_per_product': r'R.Trip ($\uparrow$)',
        'perc_class_and_name_correct_samples_per_product': r'Name ($\uparrow$)',
        #'percentage_products_with_class_correct': r'class ($\uparrow$)',
        #'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        # 'products_with_max_tanimoto_to_starting': r'to SM ($\uparrow$)',
        #'percentage_products_with_rxn_name_correct': r'name ($\uparrow$)',
        #'percentage_products_with_round_trip_correct': r'RT ($\uparrow$)',
    }
    metrics = metric_display_names.keys()
    bold_best = {
        'completion_rate': 'high',
        'avg_topk_1': 'high',
        'avg_topk_3': 'high',
        'avg_topk_5': 'high',
        'avg_topk_10': 'high',
        'avg_topk_50': 'high',
        'perc_samples_per_product': 'high',
        'percentage_products_with_class_correct': 'high',
        'percentage_products_with_class_and_round_trip_correct': 'high',
        'percentage_products_with_class_and_name_correct': 'high',
        'perc_class_and_round_trip_correct_samples_per_product': 'high',
        'perc_class_and_name_correct_samples_per_product': 'high',
        #'avg_tanimoto_to_starting': 'high',
        # 'products_with_max_tanimoto_to_starting': 'high',
        #'percentage_products_with_rxn_name_correct': 'high',
        'percentage_products_with_round_trip_correct': 'high',
    }
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        results=updated_aggregates,  # Use updated aggregates with unique keys
        method_names=method_names,
        method_categories=method_categories,
        method_groups=method_groups,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        decimal_places=2,
        highlight_methods=highlight_methods,
        highlight_color=highlight_color,
        highlight_per_group=highlight_per_group,
    )
    latex_output_path = os.path.join(
        PROJECT_ROOT,
        'paper',
        'iclr2026',
        'tables',
        table_name
    )
    if save_table:
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def detailed_class_analysis_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    highlight_per_group=True,
    caption='Manual synthesis metrics',
    label='tab:manual-synthesis-metrics',
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
):
    """
    Get latex table for manual synthesis metrics.
    
    Uses composite keys (method_name + index) to handle duplicate method names
    across different training datasets.
    """
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        updated_aggregates.append(updated_agg)

    metric_display_names = {
        #"avg_topk_100": r'top-100',
        #'perc_samples_per_product': r'Unique',
        'perc_class_correct_samples_per_product': r'Class',
        #'percentage_products_with_class_and_round_trip_correct': r'Prod.',
        "perc_class_and_round_trip_correct_samples_per_product": r'R.Trip',
        'perc_class_and_name_correct_samples_per_product': r'Name',
        'percentage_products_with_class_and_round_trip_correct': r'Prod. R.',
        'percentage_products_with_class_and_name_correct': r'Prod. N.',
        #'avg_tanimoto_to_starting': r'TA',
        #'perc_rxn_name_correct_samples_per_product': r'Named',
        #'percentage_products_with_rxn_name_correct': r'Correct',
        #'percentage_products_with_round_trip_correct': r'Correct',
        #'perc_round_trip_correct_samples_per_product': r'R.Trip',
        #'percentage_products_with_class_and_name_correct': r'Prod.',
    }
    metric_display_names_line2 = {
        'fully_completed_routes': r'route ($\uparrow$)',
        "avg_topk_1": r'($\uparrow$)',
        "avg_topk_5": r'($\uparrow$)',
        "avg_topk_10": r'($\uparrow$)',
        "avg_topk_50": r'($\uparrow$)',
        "avg_topk_100": r'($\uparrow$)',
        'avg_topk_after_filtering_1': r'($\uparrow$)',
        'avg_topk_after_filtering_5': r'($\uparrow$)',
        'avg_topk_after_filtering_50': r'($\uparrow$)',
        'avg_topk_after_filtering_100': r'($\uparrow$)',
        'perc_samples_per_product': r'samples ($\uparrow$)',
        'percentage_products_with_class_correct': r'class ($\uparrow$)',
        'avg_class_correct_samples_per_product': r'class ($\uparrow$)',
        'percentage_products_with_class_and_round_trip_correct': r'($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_class_correct_samples_per_product': r'($\uparrow$)',
        'products_with_max_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_rxn_name_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_round_trip_correct': r'R.Trip ($\uparrow$)',
        'percentage_products_with_rxn_name_correct': r'name ($\uparrow$)',
        'perc_round_trip_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_class_and_name_correct': r'($\uparrow$)',
        "perc_class_and_round_trip_correct_samples_per_product": r'($\uparrow$)',
        "perc_class_and_name_correct_samples_per_product": r'($\uparrow$)',
    }
    metrics = metric_display_names.keys()
    bold_best = {
        'fully_completed_routes': 'high',
        'avg_topk_after_filtering_1': 'high',
        'avg_topk_after_filtering_5': 'high',
        'avg_topk_after_filtering_50': 'high',
        'avg_topk_after_filtering_100': 'high',
        'avg_topk_1': 'high',
        'avg_topk_5': 'high',
        'avg_topk_10': 'high',
        'avg_topk_50': 'high',
        'avg_topk_100': 'high',
        'perc_samples_per_product': 'high',
        'percentage_products_with_class_correct': 'high',
        'avg_class_correct_samples_per_product': 'high',
        'avg_tanimoto_to_starting': 'high',
        'perc_class_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_round_trip_correct': 'high',
        'products_with_max_tanimoto_to_starting': 'high',
        'percentage_products_with_round_trip_correct': 'high',
        'perc_round_trip_correct_samples_per_product': 'high',
        'perc_rxn_name_correct_samples_per_product': 'high',
        'avg_round_trip_correct_samples_per_product': 'high',
        'avg_rxn_name_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_name_correct': 'high',
        "perc_class_and_round_trip_correct_samples_per_product": 'high',
        "perc_class_and_name_correct_samples_per_product": 'high',
    }
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        results=updated_aggregates,  # Use updated aggregates with unique keys
        method_names=method_names,
        method_categories=method_categories,
        method_groups=method_groups,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        decimal_places=3,
        highlight_methods=['Rsmiles-TG$_{\\text{rxn}}$', 'Rsmiles-TG$_{\\text{sim}}$'],
        highlight_color=highlight_color,
        highlight_per_group=highlight_per_group,
        use_full_width=use_full_width
    )
    # Uncomment and adjust paths as needed
    latex_output_path = os.path.join(
        latex_output_dir,
        table_name
    )
    if save_table:
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def manual_synthesis_with_random_reaction_types_results_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    highlight_per_group=True,
    caption='Manual synthesis metrics',
    label='tab:manual-synthesis-metrics',
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
):
    """
    Get latex table for manual synthesis metrics.
    
    Uses composite keys (method_name + index) to handle duplicate method names
    across different training datasets.
    """
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        updated_aggregates.append(updated_agg)

    metric_display_names = {
        #"avg_topk_100": r'top-100',
        #'perc_samples_per_product': r'Unique',
        'perc_class_correct_samples_per_product': r'Class',
        #'percentage_products_with_class_and_round_trip_correct': r'Prod.',
        "perc_class_and_round_trip_correct_samples_per_product": r'R.Trip',
        'perc_class_and_name_correct_samples_per_product': r'Name',
        'percentage_products_with_class_and_round_trip_correct': r'Prod. R.',
        'percentage_products_with_class_and_name_correct': r'Prod. N.',
        #'avg_tanimoto_to_starting': r'TA',
        #'perc_rxn_name_correct_samples_per_product': r'Named',
        #'percentage_products_with_rxn_name_correct': r'Correct',
        #'percentage_products_with_round_trip_correct': r'Correct',
        #'perc_round_trip_correct_samples_per_product': r'R.Trip',
        #'percentage_products_with_class_and_name_correct': r'Prod.',
    }
    metric_display_names_line2 = {
        'fully_completed_routes': r'route ($\uparrow$)',
        "avg_topk_1": r'($\uparrow$)',
        "avg_topk_5": r'($\uparrow$)',
        "avg_topk_10": r'($\uparrow$)',
        "avg_topk_50": r'($\uparrow$)',
        "avg_topk_100": r'($\uparrow$)',
        'avg_topk_after_filtering_1': r'($\uparrow$)',
        'avg_topk_after_filtering_5': r'($\uparrow$)',
        'avg_topk_after_filtering_50': r'($\uparrow$)',
        'avg_topk_after_filtering_100': r'($\uparrow$)',
        'perc_samples_per_product': r'samples ($\uparrow$)',
        'percentage_products_with_class_correct': r'class ($\uparrow$)',
        'avg_class_correct_samples_per_product': r'class ($\uparrow$)',
        'percentage_products_with_class_and_round_trip_correct': r'($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_class_correct_samples_per_product': r'($\uparrow$)',
        'products_with_max_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_rxn_name_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_round_trip_correct': r'R.Trip ($\uparrow$)',
        'percentage_products_with_rxn_name_correct': r'name ($\uparrow$)',
        'perc_round_trip_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_class_and_name_correct': r'($\uparrow$)',
        "perc_class_and_round_trip_correct_samples_per_product": r'($\uparrow$)',
        "perc_class_and_name_correct_samples_per_product": r'($\uparrow$)',
    }
    metrics = metric_display_names.keys()
    bold_best = {
        'fully_completed_routes': 'high',
        'avg_topk_after_filtering_1': 'high',
        'avg_topk_after_filtering_5': 'high',
        'avg_topk_after_filtering_50': 'high',
        'avg_topk_after_filtering_100': 'high',
        'avg_topk_1': 'high',
        'avg_topk_5': 'high',
        'avg_topk_10': 'high',
        'avg_topk_50': 'high',
        'avg_topk_100': 'high',
        'perc_samples_per_product': 'high',
        'percentage_products_with_class_correct': 'high',
        'avg_class_correct_samples_per_product': 'high',
        'avg_tanimoto_to_starting': 'high',
        'perc_class_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_round_trip_correct': 'high',
        'products_with_max_tanimoto_to_starting': 'high',
        'percentage_products_with_round_trip_correct': 'high',
        'perc_round_trip_correct_samples_per_product': 'high',
        'perc_rxn_name_correct_samples_per_product': 'high',
        'avg_round_trip_correct_samples_per_product': 'high',
        'avg_rxn_name_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_name_correct': 'high',
        "perc_class_and_round_trip_correct_samples_per_product": 'high',
        "perc_class_and_name_correct_samples_per_product": 'high',
    }
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        results=updated_aggregates,  # Use updated aggregates with unique keys
        method_names=method_names,
        method_categories=method_categories,
        method_groups=method_groups,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        decimal_places=3,
        highlight_methods=['Rsmiles-TG$_{\\text{rxn}}$', 'Rsmiles-TG$_{\\text{sim}}$'],
        highlight_color=highlight_color,
        highlight_per_group=highlight_per_group,
        use_full_width=use_full_width
    )
    # Uncomment and adjust paths as needed
    latex_output_path = os.path.join(
        latex_output_dir,
        table_name
    )
    if save_table:
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def single_step_results_sample_quality_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    highlight_per_group=True,
    caption='Manual synthesis metrics',
    label='tab:manual-synthesis-metrics',
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
):
    """
    Get latex table for manual synthesis metrics.
    
    Uses composite keys (method_name + index) to handle duplicate method names
    across different training datasets.
    """
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        updated_aggregates.append(updated_agg)
    metric_display_names = {
        #"avg_topk_100": r'top-100',
        #'perc_samples_per_product': r'Unique',
        'perc_class_correct_samples_per_product': r'Class',
        #'percentage_products_with_class_and_round_trip_correct': r'Prod.',
        "perc_class_and_round_trip_correct_samples_per_product": r'R.Trip',
        'perc_class_and_name_correct_samples_per_product': r'Name',
        'avg_tanimoto_to_starting': r'TA',
        #'perc_rxn_name_correct_samples_per_product': r'Named',
        #'percentage_products_with_rxn_name_correct': r'Correct',
        #'percentage_products_with_round_trip_correct': r'Correct',
        #'perc_round_trip_correct_samples_per_product': r'R.Trip',
        #'percentage_products_with_class_and_name_correct': r'Prod.',
    }
    metric_display_names_line2 = {
        'fully_completed_routes': r'route ($\uparrow$)',
        "avg_topk_1": r'($\uparrow$)',
        "avg_topk_5": r'($\uparrow$)',
        "avg_topk_10": r'($\uparrow$)',
        "avg_topk_50": r'($\uparrow$)',
        "avg_topk_100": r'($\uparrow$)',
        'avg_topk_after_filtering_1': r'($\uparrow$)',
        'avg_topk_after_filtering_5': r'($\uparrow$)',
        'avg_topk_after_filtering_50': r'($\uparrow$)',
        'avg_topk_after_filtering_100': r'($\uparrow$)',
        'perc_samples_per_product': r'samples ($\uparrow$)',
        'percentage_products_with_class_correct': r'class ($\uparrow$)',
        'avg_class_correct_samples_per_product': r'class ($\uparrow$)',
        'percentage_products_with_class_and_round_trip_correct': r'R.Trip ($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_class_correct_samples_per_product': r'($\uparrow$)',
        'products_with_max_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_rxn_name_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_round_trip_correct': r'R.Trip ($\uparrow$)',
        'percentage_products_with_rxn_name_correct': r'name ($\uparrow$)',
        'perc_round_trip_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_class_and_name_correct': r'Name ($\uparrow$)',
        "perc_class_and_round_trip_correct_samples_per_product": r'($\uparrow$)',
        "perc_class_and_name_correct_samples_per_product": r'($\uparrow$)',
    }
    metrics = metric_display_names.keys()
    bold_best = {
        'fully_completed_routes': 'high',
        'avg_topk_after_filtering_1': 'high',
        'avg_topk_after_filtering_5': 'high',
        'avg_topk_after_filtering_50': 'high',
        'avg_topk_after_filtering_100': 'high',
        'avg_topk_1': 'high',
        'avg_topk_5': 'high',
        'avg_topk_10': 'high',
        'avg_topk_50': 'high',
        'avg_topk_100': 'high',
        'perc_samples_per_product': 'high',
        'percentage_products_with_class_correct': 'high',
        'avg_class_correct_samples_per_product': 'high',
        'avg_tanimoto_to_starting': 'high',
        'perc_class_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_round_trip_correct': 'high',
        'products_with_max_tanimoto_to_starting': 'high',
        'percentage_products_with_round_trip_correct': 'high',
        'perc_round_trip_correct_samples_per_product': 'high',
        'perc_rxn_name_correct_samples_per_product': 'high',
        'avg_round_trip_correct_samples_per_product': 'high',
        'avg_rxn_name_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_name_correct': 'high',
        "perc_class_and_round_trip_correct_samples_per_product": 'high',
        "perc_class_and_name_correct_samples_per_product": 'high',
    }
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        results=updated_aggregates,  # Use updated aggregates with unique keys
        method_names=method_names,
        method_categories=method_categories,
        method_groups=method_groups,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        decimal_places=2,
        highlight_methods=['Rsmiles-TG$_{\\text{rxn}}$', 'Rsmiles-TG$_{\\text{sim}}$'],
        highlight_color=highlight_color,
        highlight_per_group=highlight_per_group,
        use_full_width=use_full_width
    )
    # Uncomment and adjust paths as needed
    latex_output_path = os.path.join(
        latex_output_dir,
        table_name
    )
    if save_table:
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def manual_synthesis_tanimoto_results_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    highlight_per_group=True,
    add_route_info=False,
    rare_reaction_types=None,
    per_class_metric_name='products_with_class_and_round_trip_correct_samples',
    caption='Manual synthesis metrics',
    label='tab:manual-synthesis-metrics',
    add_topk_metrics=False,
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
):
    """
    Get latex table for manual synthesis metrics.
    
    Uses composite keys (method_name + index) to handle duplicate method names
    across different training datasets.
    """
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        # add rare reaction types to the updated aggregates
        for t in rare_reaction_types:
            if 'per_class_results' in agg and t in agg['per_class_results']:
                per_class = agg['per_class_results'][t]
                updated_agg[f'perc_class_correct_samples_per_product_{t}'] = per_class.get('perc_class_correct_samples_per_product', 0)
                updated_agg[f'avg_class_correct_samples_per_product_{t}'] = per_class.get('avg_class_correct_samples_per_product', 0)
                updated_agg[f'products_with_round_trip_correct_samples_{t}'] = per_class.get('products_with_round_trip_correct_samples', 0)
                updated_agg[f'avg_round_trip_correct_samples_per_product_{t}'] = per_class.get('avg_round_trip_correct_samples_per_product', 0)
                updated_agg[f'products_with_class_correct_samples_{t}'] = per_class.get('products_with_class_correct_samples', 0)
                updated_agg[f'products_with_class_and_round_trip_correct_samples_{t}'] = per_class.get('products_with_class_and_round_trip_correct_samples', 0)
                updated_agg[f'avg_tanimoto_to_starting_{t}'] = per_class.get('avg_tanimoto_to_starting', 0)
                updated_agg[f'products_with_max_tanimoto_to_starting_{t}'] = per_class.get('products_with_max_tanimoto_to_starting', 0)
                updated_agg[f'max_tanimoto_to_starting_{t}'] = per_class.get('max_tanimoto_to_starting', 0)
                updated_agg[f'avg_tanimoto_to_immediate_starting_{t}'] = per_class.get('avg_tanimoto_to_immediate_starting', 0)
            else:
                updated_agg[f'products_with_class_and_round_trip_correct_samples_{t}'] = 0
                updated_agg[f'avg_round_trip_correct_samples_per_product_{t}'] = 0
                updated_agg[f'products_with_class_correct_samples_{t}'] = 0
                updated_agg[f'avg_class_correct_samples_per_product_{t}'] = 0
                updated_agg[f'perc_class_correct_samples_per_product_{t}'] = 0
                updated_agg[f'avg_tanimoto_to_starting_{t}'] = 0
                updated_agg[f'products_with_max_tanimoto_to_starting_{t}'] = 0
                updated_agg[f'max_tanimoto_to_starting_{t}'] = 0
                updated_agg[f'avg_tanimoto_to_immediate_starting_{t}'] = 0
                updated_agg[f'products_with_round_trip_correct_samples_{t}'] = 0
        updated_aggregates.append(updated_agg)
    print(updated_aggregates[0])

    if add_topk_metrics:
        metric_display_names = {
            'fully_completed_routes': r'Route',
            'avg_topk_1': r'Top1',
            'avg_topk_5': r'Top5',
            'avg_topk_50': r'Top50',
            'avg_tanimoto_to_immediate_starting': r'Avg. Tanimoto',
            'avg_class_correct_samples_per_product': r'Class'
        }
    else:
        metric_display_names = {}
    for t in rare_reaction_types:
        #metric_display_names[f'perc_class_correct_samples_per_product_{t}'] = f' Cls={t} '
        #metric_display_names[f'avg_class_correct_samples_per_product_{t}'] = f' Cls={t} '
        metric_display_names[f'{per_class_metric_name}_{t}'] = f' Cls={t} '
        #metric_display_names[f'percentage_products_with_class_and_round_trip_correct_{t}'] = f'R.Trip. {t}'
    if add_route_info:
        metric_display_names = {
            'fully_completed_routes': r'Route',
            **metric_display_names,
        }
    metric_display_names_line2 = {
        'fully_completed_routes': r'($\uparrow$)',
        "avg_topk_1": r'($\uparrow$)',
        "avg_topk_5": r'($\uparrow$)',
        "avg_topk_10": r'($\uparrow$)',
        "avg_topk_50": r'($\uparrow$)',
        "avg_topk_100": r'($\uparrow$)',
        'avg_topk_after_filtering_1': r'($\uparrow$)',
        'avg_topk_after_filtering_5': r'($\uparrow$)',
        'avg_topk_after_filtering_50': r'($\uparrow$)',
        'avg_topk_after_filtering_100': r'($\uparrow$)',
        'perc_samples_per_product': r'samples ($\uparrow$)',
        'percentage_products_with_class_correct': r'class ($\uparrow$)',
        'avg_class_correct_samples_per_product': r'class ($\uparrow$)',
        'percentage_products_with_class_and_round_trip_correct': r'($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'avg_tanimoto_to_immediate_starting': r'to IM ($\uparrow$)',
        'perc_class_correct_samples_per_product': r'per prod ($\uparrow$)',
        'products_with_max_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_rxn_name_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_round_trip_correct': r'($\uparrow$)',
        'percentage_products_with_rxn_name_correct': r'($\uparrow$)',
        'perc_round_trip_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_class_and_name_correct': r'($\uparrow$)',
        "perc_class_and_round_trip_correct_samples_per_product": r'per prod ($\uparrow$)',
        "perc_class_and_name_correct_samples_per_product": r'Name ($\uparrow$)',
        'avg_tanimoto_to_immediate_starting': r'to IM ($\uparrow$)',
    }
    for t in rare_reaction_types:
        #metric_display_names_line2[f'perc_class_correct_samples_per_product_{t}'] = r'($\uparrow$)'
        #metric_display_names_line2[f'avg_class_correct_samples_per_product_{t}'] = r'($\uparrow$)'
        metric_display_names_line2[f'{per_class_metric_name}_{t}'] = r'($\uparrow$)'
        #metric_display_names_line2[f'percentage_products_with_class_and_round_trip_correct_{t}'] = r'($\uparrow$)'
    metrics = metric_display_names.keys()
    bold_best = {
        'fully_completed_routes': 'high',
        'avg_topk_after_filtering_1': 'high',
        'avg_topk_after_filtering_5': 'high',
        'avg_topk_after_filtering_50': 'high',
        'avg_topk_after_filtering_100': 'high',
        'avg_topk_1': 'high',
        'avg_topk_5': 'high',
        'avg_topk_10': 'high',
        'avg_topk_50': 'high',
        'avg_topk_100': 'high',
        'perc_samples_per_product': 'high',
        'percentage_products_with_class_correct': 'high',
        'avg_class_correct_samples_per_product': 'high',
        'avg_tanimoto_to_starting': 'high',
        'perc_class_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_round_trip_correct': 'high',
        'products_with_max_tanimoto_to_starting': 'high',
        'percentage_products_with_round_trip_correct': 'high',
        'perc_round_trip_correct_samples_per_product': 'high',
        'perc_rxn_name_correct_samples_per_product': 'high',
        'avg_round_trip_correct_samples_per_product': 'high',
        'avg_rxn_name_correct_samples_per_product': 'high',
        'avg_tanimoto_to_immediate_starting': 'high',
        'percentage_products_with_class_and_name_correct': 'high',
        "perc_class_and_round_trip_correct_samples_per_product": 'high',
        "perc_class_and_name_correct_samples_per_product": 'high',
        "products_with_class_and_round_trip_correct_samples": 'high',
    }
    for t in rare_reaction_types:
        bold_best[f'perc_class_correct_samples_per_product_{t}'] = 'high'
        bold_best[f'avg_class_correct_samples_per_product_{t}'] = 'high'
        bold_best[f'products_with_class_correct_samples_{t}'] = 'high'
        bold_best[f'avg_round_trip_correct_samples_per_product_{t}'] = 'high'
        bold_best[f'avg_tanimoto_to_starting_{t}'] = 'high'
        bold_best[f'products_with_class_and_round_trip_correct_samples_{t}'] = 'high'
        bold_best[f'max_tanimoto_to_starting_{t}'] = 'high'
        bold_best[f'products_with_max_tanimoto_to_starting_{t}'] = 'high'
        bold_best[f'avg_tanimoto_to_immediate_starting_{t}'] = 'high'
        bold_best[f'products_with_round_trip_correct_samples_{t}'] = 'high'
        bold_best[f'avg_round_trip_correct_samples_per_product_{t}'] = 'high'
        # avg_tanimoto_to_immediate_starting
        bold_best[f'avg_tanimoto_to_immediate_starting_{t}'] = 'high'
    latex_output_path = os.path.join(
        latex_output_dir,
        table_name
    )
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        results=updated_aggregates,  # Use updated aggregates with unique keys
        method_names=method_names,
        method_categories=method_categories,
        method_groups=method_groups,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        decimal_places=2,
        highlight_methods=[r'Rsmiles-'],
        highlight_color=highlight_color,
        highlight_per_group=highlight_per_group,
        use_full_width=use_full_width
    )
    # Uncomment and adjust paths as needed
    if save_table:
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table


def manual_synthesis_reaction_type_results_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    highlight_per_group=True,
    add_route_info=False,
    rare_reaction_types=None,
    per_class_metric_name='products_with_class_and_round_trip_correct_samples',
    caption='Manual synthesis metrics',
    label='tab:manual-synthesis-metrics',
    add_topk_metrics=False,
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
):
    """
    Get latex table for manual synthesis metrics.
    
    Uses composite keys (method_name + index) to handle duplicate method names
    across different training datasets.
    """
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        # add rare reaction types to the updated aggregates
        for t in rare_reaction_types:
            if 'per_class_results' in agg and t in agg['per_class_results']:
                per_class = agg['per_class_results'][t]
                updated_agg[f'perc_class_correct_samples_per_product_{t}'] = per_class.get('perc_class_correct_samples_per_product', 0)
                updated_agg[f'avg_class_correct_samples_per_product_{t}'] = per_class.get('avg_class_correct_samples_per_product', 0)
                updated_agg[f'products_with_round_trip_correct_samples_{t}'] = per_class.get('products_with_round_trip_correct_samples', 0)
                updated_agg[f'avg_round_trip_correct_samples_per_product_{t}'] = per_class.get('avg_round_trip_correct_samples_per_product', 0)
                updated_agg[f'products_with_class_correct_samples_{t}'] = per_class.get('products_with_class_correct_samples', 0)
                updated_agg[f'products_with_class_and_round_trip_correct_samples_{t}'] = per_class.get('products_with_class_and_round_trip_correct_samples', 0)
                updated_agg[f'avg_tanimoto_to_starting_{t}'] = per_class.get('avg_tanimoto_to_starting', 0)
                updated_agg[f'products_with_max_tanimoto_to_starting_{t}'] = per_class.get('products_with_max_tanimoto_to_starting', 0)
                updated_agg[f'max_tanimoto_to_starting_{t}'] = per_class.get('max_tanimoto_to_starting', 0)
                updated_agg[f'avg_tanimoto_to_immediate_starting_{t}'] = per_class.get('avg_tanimoto_to_immediate_starting', 0)
            else:
                updated_agg[f'products_with_class_and_round_trip_correct_samples_{t}'] = 0
                updated_agg[f'avg_round_trip_correct_samples_per_product_{t}'] = 0
                updated_agg[f'products_with_class_correct_samples_{t}'] = 0
                updated_agg[f'avg_class_correct_samples_per_product_{t}'] = 0
                updated_agg[f'perc_class_correct_samples_per_product_{t}'] = 0
                updated_agg[f'avg_tanimoto_to_starting_{t}'] = 0
                updated_agg[f'products_with_max_tanimoto_to_starting_{t}'] = 0
                updated_agg[f'max_tanimoto_to_starting_{t}'] = 0
                updated_agg[f'avg_tanimoto_to_immediate_starting_{t}'] = 0
                updated_agg[f'products_with_round_trip_correct_samples_{t}'] = 0
        updated_aggregates.append(updated_agg)
    print(updated_aggregates[0])

    if add_topk_metrics:
        metric_display_names = {
            'fully_completed_routes': r'Route',
            'avg_topk_1': r'Top1',
            'avg_topk_5': r'Top5',
            'avg_topk_50': r'Top50'
        }
    else:
        metric_display_names = {}
    for t in rare_reaction_types:
        #metric_display_names[f'perc_class_correct_samples_per_product_{t}'] = f' Cls={t} '
        #metric_display_names[f'avg_class_correct_samples_per_product_{t}'] = f' Cls={t} '
        metric_display_names[f'{per_class_metric_name}_{t}'] = f' Cls={t} '
        #metric_display_names[f'percentage_products_with_class_and_round_trip_correct_{t}'] = f'R.Trip. {t}'
    if add_route_info:
        metric_display_names = {
            'fully_completed_routes': r'Route',
            **metric_display_names,
        }
    metric_display_names_line2 = {
        'fully_completed_routes': r'($\uparrow$)',
        "avg_topk_1": r'($\uparrow$)',
        "avg_topk_5": r'($\uparrow$)',
        "avg_topk_10": r'($\uparrow$)',
        "avg_topk_50": r'($\uparrow$)',
        "avg_topk_100": r'($\uparrow$)',
        'avg_topk_after_filtering_1': r'($\uparrow$)',
        'avg_topk_after_filtering_5': r'($\uparrow$)',
        'avg_topk_after_filtering_50': r'($\uparrow$)',
        'avg_topk_after_filtering_100': r'($\uparrow$)',
        'perc_samples_per_product': r'samples ($\uparrow$)',
        'percentage_products_with_class_correct': r'class ($\uparrow$)',
        'avg_class_correct_samples_per_product': r'class ($\uparrow$)',
        'percentage_products_with_class_and_round_trip_correct': r'($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'avg_tanimoto_to_immediate_starting': r'to IM ($\uparrow$)',
        'perc_class_correct_samples_per_product': r'per prod ($\uparrow$)',
        'products_with_max_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_rxn_name_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_round_trip_correct': r'($\uparrow$)',
        'percentage_products_with_rxn_name_correct': r'($\uparrow$)',
        'perc_round_trip_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_class_and_name_correct': r'($\uparrow$)',
        "perc_class_and_round_trip_correct_samples_per_product": r'per prod ($\uparrow$)',
        "perc_class_and_name_correct_samples_per_product": r'Name ($\uparrow$)',
        'avg_tanimoto_to_immediate_starting': r'to IM ($\uparrow$)',
    }
    for t in rare_reaction_types:
        #metric_display_names_line2[f'perc_class_correct_samples_per_product_{t}'] = r'($\uparrow$)'
        #metric_display_names_line2[f'avg_class_correct_samples_per_product_{t}'] = r'($\uparrow$)'
        metric_display_names_line2[f'{per_class_metric_name}_{t}'] = r'($\uparrow$)'
        #metric_display_names_line2[f'percentage_products_with_class_and_round_trip_correct_{t}'] = r'($\uparrow$)'
    metrics = metric_display_names.keys()
    bold_best = {
        'fully_completed_routes': 'high',
        'avg_topk_after_filtering_1': 'high',
        'avg_topk_after_filtering_5': 'high',
        'avg_topk_after_filtering_50': 'high',
        'avg_topk_after_filtering_100': 'high',
        'avg_topk_1': 'high',
        'avg_topk_5': 'high',
        'avg_topk_10': 'high',
        'avg_topk_50': 'high',
        'avg_topk_100': 'high',
        'perc_samples_per_product': 'high',
        'percentage_products_with_class_correct': 'high',
        'avg_class_correct_samples_per_product': 'high',
        'avg_tanimoto_to_starting': 'high',
        'perc_class_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_round_trip_correct': 'high',
        'products_with_max_tanimoto_to_starting': 'high',
        'percentage_products_with_round_trip_correct': 'high',
        'perc_round_trip_correct_samples_per_product': 'high',
        'perc_rxn_name_correct_samples_per_product': 'high',
        'avg_round_trip_correct_samples_per_product': 'high',
        'avg_rxn_name_correct_samples_per_product': 'high',
        'avg_tanimoto_to_immediate_starting': 'high',
        'percentage_products_with_class_and_name_correct': 'high',
        "perc_class_and_round_trip_correct_samples_per_product": 'high',
        "perc_class_and_name_correct_samples_per_product": 'high',
        "products_with_class_and_round_trip_correct_samples": 'high',
    }
    for t in rare_reaction_types:
        bold_best[f'perc_class_correct_samples_per_product_{t}'] = 'high'
        bold_best[f'avg_class_correct_samples_per_product_{t}'] = 'high'
        bold_best[f'products_with_class_correct_samples_{t}'] = 'high'
        bold_best[f'avg_round_trip_correct_samples_per_product_{t}'] = 'high'
        bold_best[f'avg_tanimoto_to_starting_{t}'] = 'high'
        bold_best[f'products_with_class_and_round_trip_correct_samples_{t}'] = 'high'
        bold_best[f'max_tanimoto_to_starting_{t}'] = 'high'
        bold_best[f'products_with_max_tanimoto_to_starting_{t}'] = 'high'
        bold_best[f'avg_tanimoto_to_immediate_starting_{t}'] = 'high'
        bold_best[f'products_with_round_trip_correct_samples_{t}'] = 'high'
        bold_best[f'avg_round_trip_correct_samples_per_product_{t}'] = 'high'
        # avg_tanimoto_to_immediate_starting
        bold_best[f'avg_tanimoto_to_immediate_starting_{t}'] = 'high'
    latex_output_path = os.path.join(
        latex_output_dir,
        table_name
    )
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        results=updated_aggregates,  # Use updated aggregates with unique keys
        method_names=method_names,
        method_categories=method_categories,
        method_groups=method_groups,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        decimal_places=2,
        highlight_methods=[r'Rsmiles-'],
        highlight_color=highlight_color,
        highlight_per_group=highlight_per_group,
        use_full_width=use_full_width
    )
    # Uncomment and adjust paths as needed
    if save_table:
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def manual_synthesis_results_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    highlight_per_group=True,
    add_route_info=False,
    caption='Manual synthesis metrics',
    label='tab:manual-synthesis-metrics',
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
):
    """
    Get latex table for manual synthesis metrics.
    
    Uses composite keys (method_name + index) to handle duplicate method names
    across different training datasets.
    """
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        updated_aggregates.append(updated_agg)
    metric_display_names = {
        #'fully_completed_routes': r'Exact',
        # 'avg_topk_after_filtering_1': r'top-1',
        # 'avg_topk_after_filtering_5': r'top-5',
        # 'avg_topk_after_filtering_50': r'top-50',
        # 'avg_topk_after_filtering_100': r'top-100',
        "avg_topk_1": r'Top1',
        "avg_topk_5": r'Top5',
        #"avg_topk_10": r'top-10',
        "avg_topk_50": r'Top50',
        #"avg_topk_100": r'top-100',
        #"perc_samples_per_product': r'Unique',
        #'perc_samples_per_product': r'Unique',
        #'percentage_products_with_class_correct': r'Correct',
        #'perc_class_correct_samples_per_product': r'Avg. class',
        #'perc_class_correct_samples_per_product': r'Correct',
        'percentage_products_with_class_and_round_trip_correct': r'R.Trip.',
        #"perc_class_and_round_trip_correct_samples_per_product": r'Samp.',
        #'products_with_max_tanimoto_to_starting': r'TA',
        #'avg_tanimoto_to_starting': r'TA',
        #'perc_rxn_name_correct_samples_per_product': r'Avg. name ',
        #'percentage_products_with_rxn_name_correct': r'Correct',
        #'percentage_products_with_round_trip_correct': r'Correct',
        #'perc_round_trip_correct_samples_per_product': r'Avg. C\&R.Trip',
        'percentage_products_with_class_and_name_correct': r'Name',
        #'perc_class_and_name_correct_samples_per_product': r'Samp.',
    }
    if add_route_info:
        metric_display_names = {
            'fully_completed_routes': r'Route',
            **metric_display_names,
        }
    metric_display_names_line2 = {
        'fully_completed_routes': r'($\uparrow$)',
        "avg_topk_1": r'($\uparrow$)',
        "avg_topk_5": r'($\uparrow$)',
        "avg_topk_10": r'($\uparrow$)',
        "avg_topk_50": r'($\uparrow$)',
        "avg_topk_100": r'($\uparrow$)',
        'avg_topk_after_filtering_1': r'($\uparrow$)',
        'avg_topk_after_filtering_5': r'($\uparrow$)',
        'avg_topk_after_filtering_50': r'($\uparrow$)',
        'avg_topk_after_filtering_100': r'($\uparrow$)',
        'perc_samples_per_product': r'samples ($\uparrow$)',
        'percentage_products_with_class_correct': r'class ($\uparrow$)',
        'avg_class_correct_samples_per_product': r'class ($\uparrow$)',
        'percentage_products_with_class_and_round_trip_correct': r'($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_class_correct_samples_per_product': r'per prod ($\uparrow$)',
        'products_with_max_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'avg_tanimoto_to_starting': r'to SM ($\uparrow$)',
        'perc_rxn_name_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_round_trip_correct': r'($\uparrow$)',
        'percentage_products_with_rxn_name_correct': r'($\uparrow$)',
        'perc_round_trip_correct_samples_per_product': r'per prod ($\uparrow$)',
        'percentage_products_with_class_and_name_correct': r'($\uparrow$)',
        "perc_class_and_round_trip_correct_samples_per_product": r'per prod ($\uparrow$)',
        "perc_class_and_name_correct_samples_per_product": r'Name ($\uparrow$)',
    }
    metrics = metric_display_names.keys()
    bold_best = {
        'fully_completed_routes': 'high',
        'avg_topk_after_filtering_1': 'high',
        'avg_topk_after_filtering_5': 'high',
        'avg_topk_after_filtering_50': 'high',
        'avg_topk_after_filtering_100': 'high',
        'avg_topk_1': 'high',
        'avg_topk_5': 'high',
        'avg_topk_10': 'high',
        'avg_topk_50': 'high',
        'avg_topk_100': 'high',
        'perc_samples_per_product': 'high',
        'percentage_products_with_class_correct': 'high',
        'avg_class_correct_samples_per_product': 'high',
        'avg_tanimoto_to_starting': 'high',
        'perc_class_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_round_trip_correct': 'high',
        'products_with_max_tanimoto_to_starting': 'high',
        'percentage_products_with_round_trip_correct': 'high',
        'perc_round_trip_correct_samples_per_product': 'high',
        'perc_rxn_name_correct_samples_per_product': 'high',
        'avg_round_trip_correct_samples_per_product': 'high',
        'avg_rxn_name_correct_samples_per_product': 'high',
        'percentage_products_with_class_and_name_correct': 'high',
        "perc_class_and_round_trip_correct_samples_per_product": 'high',
        "perc_class_and_name_correct_samples_per_product": 'high',
    }
    latex_output_path = os.path.join(
        latex_output_dir,
        table_name
    )
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        results=updated_aggregates,  # Use updated aggregates with unique keys
        method_names=method_names,
        method_categories=method_categories,
        method_groups=method_groups,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        decimal_places=2,
        highlight_methods=['Rsmiles-TG$_{\\text{rxn}}$', 'Rsmiles-TG$_{\\text{sim}}$'],
        highlight_color=highlight_color,
        highlight_per_group=highlight_per_group,
        use_full_width=use_full_width
    )
    # Uncomment and adjust paths as needed
    if save_table:
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def search_results_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    caption='Search metrics',
    label='tab:search-metrics',
    highlight_per_group=True,
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
):
    '''
        Get latex table for search metrics.

        Args:
            experiment_info: List of dictionaries containing experiment information.
            aggregates: Aggregated search results.
            table_name: Name of the table to save.
        
        Returns:
            latex_table: Latex table.
    '''
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        updated_aggregates.append(updated_agg)

    bold_best = {
        'solve_rate': 'high',           # Higher is better
        'solve_rate_with_sm': 'high',   # Higher is better
        'avg_nodes_explored': 'low',    # Lower is better
        'avg_model_calls': 'low',       # Lower is better
        'avg_time_taken': 'low',        # Lower is better
        'avg_num_nonoverlapping_routes': 'high' # Higher is better
    }
    metric_display_names = {
        'solve_rate': r'Rate',
        'solve_rate_with_sm': r'Rate w/ SM',
        'avg_nodes_explored': r'Nodes',
        'avg_model_calls': r'Calls',
        'avg_time_taken': r'Time',
        'avg_num_nonoverlapping_routes': r'N. Routes',
    }
    metric_display_names_line2 = {
        'solve_rate': r'($\uparrow$)',
        'solve_rate_with_sm': r'($\uparrow$)',
        'avg_nodes_explored': r'($\downarrow$)',
        'avg_model_calls': r'($\downarrow$)',
        'avg_time_taken': r'($\downarrow$)',
        'avg_num_nonoverlapping_routes': r'($\uparrow$)',
    }
    metrics = [
        'solve_rate',
        'solve_rate_with_sm',
        'avg_nodes_explored',
        'avg_model_calls',
        'avg_time_taken',
        'avg_num_nonoverlapping_routes',
    ]
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        method_names=method_names,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        results=updated_aggregates,
        method_categories=method_categories,
        method_groups=method_groups,
        use_siunitx=False,
        font_size="small",
        tabcolsep="4pt",
        group_header_spacing="0pt",
        group_separation="0pt",
        highlight_per_group=highlight_per_group,
        highlight_methods=highlight_methods,
        highlight_color=highlight_color,
        use_full_width=use_full_width
    )
    if save_table:
        latex_output_path = os.path.join(
            latex_output_dir,
            table_name
        )
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def search_sample_quality_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    caption='Search target metrics',
    label='tab:search-target-metrics',
    highlight_per_group=True,
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
):
    '''
        Get latex table for search metrics.

        Args:
            experiment_info: List of dictionaries containing experiment information.
            aggregates: Aggregated search results.
            table_name: Name of the table to save.
        
        Returns:
            latex_table: Latex table.
    '''
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        updated_aggregates.append(updated_agg)

    metric_display_names = {
        'target_avg_exact_match': r'Match',
        'target_avg_round_trip': r'R.Trip',
        'target_avg_rxn_type_match': r'Class',
        # 'target_avg_tanimoto_to_target': 'Avg. TA to target',
        # 'target_avg_tanimoto_to_sm': 'Avg. TA to sm',
        'target_avg_rxn_name_match': r'Name',
    }
    metric_display_names_line2 = {
        'target_avg_exact_match': r'($\uparrow$)',
        'avg_targets_with_exact_match_route': r'($\uparrow$)',
        'target_avg_round_trip': r'($\uparrow$)',
        'target_avg_rxn_type_match': r'($\uparrow$)',
        'target_avg_rxn_name_match': r'($\uparrow$)',
    }
    bold_best = {
        'target_avg_exact_match': 'high',
        'target_avg_round_trip': 'high',
        'target_avg_rxn_type_match': 'high',
        # 'target_avg_tanimoto_to_target': 'high',
        # 'target_avg_tanimoto_to_sm': 'high',
        'target_avg_rxn_name_match': 'high',
    }
    metrics = [
        'target_avg_exact_match',
        'target_avg_round_trip',
        'target_avg_rxn_type_match',
        # 'target_avg_tanimoto_to_target',
        # 'target_avg_tanimoto_to_sm',
        'target_avg_rxn_name_match',
    ]
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        method_names=method_names,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        results=updated_aggregates,
        method_categories=method_categories,
        method_groups=method_groups,
        use_siunitx=False,
        font_size="small",
        tabcolsep="4pt",
        group_header_spacing="2pt",
        group_separation="4pt",
        highlight_per_group=highlight_per_group,
        highlight_methods=highlight_methods,
        highlight_color=highlight_color,
    )
    if save_table:
        latex_output_path = os.path.join(
            latex_output_dir,
            table_name
        )
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table


def search_pistachio_sample_quality_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    caption='Search target metrics',
    label='tab:search-target-metrics',
    highlight_per_group=True,
    highlight_methods=None,
    highlight_color='highlightgreen'
):
    '''
    Get latex table for search target metrics.  

    Args:
        experiment_info: List of dictionaries containing experiment information.
        aggregates: Aggregated search results.
        table_name: Name of the table to save.
        save_table: Whether to save the table.
    
    Returns:
        latex_table: Latex table.
    '''
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        updated_aggregates.append(updated_agg)

    label = "tab:search-target-metrics"
    metric_display_names = {
        'solve_rate_with_sm': 'Rate w/ SM',
        'target_avg_round_trip': 'Avg. RT',
        'target_avg_rxn_name_match': 'Avg. name',
    }
    metric_display_names_line2 = {
        'solve_rate_with_sm': r'($\uparrow$)',
        'target_avg_round_trip': r'RT ($\uparrow$)',
        'target_avg_rxn_name_match': r'name ($\uparrow$)',
    }
    bold_best = {
        'solve_rate_with_sm': 'high',
        'target_avg_round_trip': 'high',
        'target_avg_rxn_name_match': 'high',
    }
    metrics = [
        'solve_rate_with_sm',
        'target_avg_round_trip',
        'target_avg_rxn_name_match',
    ]
    # Or pass directly to your latex table generator
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,  # Not needed
        results=updated_aggregates,
        metrics=metrics,
        method_names=method_names,
        method_categories=method_categories,
        caption=caption,
        label=label,
        bold_best=bold_best,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        decimal_places=2,
        highlight_per_group=highlight_per_group,
        highlight_methods=highlight_methods,
        highlight_color=highlight_color,
    )
    if save_table:
        latex_output_path = os.path.join(
            latex_output_dir,
            table_name
        )
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def search_pistachio_combined_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    caption='Search metrics',
    label='tab:search-metrics-combined',
    highlight_per_group=True,
    highlight_methods=None,
    highlight_color='highlightgreen',
):
    '''
    Combined table with solve rate, sample quality, and search efficiency metrics
    for Pistachio datasets.
    '''
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']
        }
        updated_aggregates.append(updated_agg)

    metrics = [
        'solve_rate',
        'solve_rate_with_sm',
        'avg_num_nonoverlapping_routes',
        'target_avg_round_trip',
        'target_avg_rxn_name_match',
        'avg_nodes_explored',
        'avg_model_calls'
    ]
    metric_display_names = {
        'solve_rate': r'Rate',
        'solve_rate_with_sm': r'Rate w/ SM',
        'target_avg_round_trip': r'R.Trip',
        'target_avg_rxn_name_match': r'Name',
        'avg_nodes_explored': r'Nodes',
        'avg_model_calls': r'Calls',
        'avg_time_taken': r'Time',
        'avg_num_nonoverlapping_routes': r'N. Routes',
    }
    metric_display_names_line2 = {
        'solve_rate': r'($\uparrow$)',
        'solve_rate_with_sm': r'($\uparrow$)',
        'target_avg_round_trip': r'($\uparrow$)',
        'target_avg_rxn_name_match': r'($\uparrow$)',
        'avg_nodes_explored': r'($\downarrow$)',
        'avg_model_calls': r'($\downarrow$)',
        'avg_time_taken': r'($\downarrow$)',
        'avg_num_nonoverlapping_routes': r'($\uparrow$)',
    }
    bold_best = {
        'solve_rate': 'high',
        'solve_rate_with_sm': 'high',
        'target_avg_round_trip': 'high',
        'target_avg_rxn_name_match': 'high',
        'avg_nodes_explored': 'low',
        'avg_model_calls': 'low',
        'avg_time_taken': 'low',
        'avg_num_nonoverlapping_routes': 'high',
    }
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        method_names=method_names,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        results=updated_aggregates,
        method_categories=method_categories,
        method_groups=method_groups,
        use_siunitx=False,
        font_size="small",
        tabcolsep="4pt",
        group_header_spacing="0pt",
        group_separation="0pt",
        highlight_per_group=highlight_per_group,
        highlight_methods=highlight_methods,
        highlight_color=highlight_color,
    )
    if save_table:
        latex_output_path = os.path.join(latex_output_dir, table_name)
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table


def search_uspto_combined_table(
    experiment_info,
    aggregates,
    latex_output_dir,
    table_name,
    save_table=True,
    caption='Search metrics',
    label='tab:search-metrics-combined',
    highlight_per_group=True,
    highlight_methods=None,
    highlight_color='highlightgreen',
    use_full_width=False,
):
    '''
    Combined table with solve rate, sample quality, and search efficiency metrics
    for USPTO datasets. Includes target_avg_rxn_type_match in addition to the
    metrics in the Pistachio combined table.
    '''
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']
        }
        updated_aggregates.append(updated_agg)

    metrics = [
        'solve_rate',
        'solve_rate_with_sm',
        'avg_num_nonoverlapping_routes',
        'target_avg_round_trip',
        'target_avg_rxn_type_match',
        'target_avg_rxn_name_match',
        'avg_nodes_explored',
        'avg_model_calls'
    ]
    metric_display_names = {
        'solve_rate': r'Rate',
        'solve_rate_with_sm': r'Rate w/ SM',
        'target_avg_round_trip': r'R.Trip',
        'target_avg_rxn_type_match': r'Class',
        'target_avg_rxn_name_match': r'Name',
        'avg_nodes_explored': r'Nodes',
        'avg_model_calls': r'Calls',
        'avg_num_nonoverlapping_routes': r'N. Routes',
    }
    metric_display_names_line2 = {
        'solve_rate': r'($\uparrow$)',
        'solve_rate_with_sm': r'($\uparrow$)',
        'target_avg_round_trip': r'($\uparrow$)',
        'target_avg_rxn_type_match': r'($\uparrow$)',
        'target_avg_rxn_name_match': r'($\uparrow$)',
        'avg_nodes_explored': r'($\downarrow$)',
        'avg_model_calls': r'($\downarrow$)',
        'avg_num_nonoverlapping_routes': r'($\uparrow$)',
    }
    bold_best = {
        'solve_rate': 'high',
        'solve_rate_with_sm': 'high',
        'target_avg_round_trip': 'high',
        'target_avg_rxn_type_match': 'high',
        'target_avg_rxn_name_match': 'high',
        'avg_nodes_explored': 'low',
        'avg_model_calls': 'low',
        'avg_num_nonoverlapping_routes': 'high',
    }
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,
        metrics=metrics,
        method_names=method_names,
        caption=caption,
        label=label,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        bold_best=bold_best,
        results=updated_aggregates,
        method_categories=method_categories,
        method_groups=method_groups,
        use_siunitx=False,
        font_size="small",
        tabcolsep="4pt",
        group_header_spacing="0pt",
        group_separation="0pt",
        highlight_per_group=highlight_per_group,
        highlight_methods=highlight_methods,
        highlight_color=highlight_color,
        use_full_width=use_full_width,
    )
    if save_table:
        latex_output_path = os.path.join(latex_output_dir, table_name)
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table


def search_sample_quality_table_(
    experiment_info,
    aggregates,
    table_name,
    save_table=True,
    caption='Search target metrics',
    label='tab:search-target-metrics',
    highlight_per_group=True,
    highlight_methods=None,
    highlight_color='highlightgreen'
):
    '''
    Get latex table for search target metrics.  

    Args:
        experiment_info: List of dictionaries containing experiment information.
        aggregates: Aggregated search results.
        table_name: Name of the table to save.
        save_table: Whether to save the table.
    
    Returns:
        latex_table: Latex table.
    '''
    # Create unique identifiers for each experiment using index
    method_names = []
    method_categories = {}
    method_groups = {}
    for i, e in enumerate(experiment_info):
        # Use index as part of key to ensure uniqueness
        unique_key = f"{e['method_name']}_{i}"
        method_names.append(unique_key)
        method_categories[unique_key] = e['category']
        method_groups[unique_key] = e['trained_on']
    # Update the aggregates to use the same unique keys
    updated_aggregates = []
    for i, agg in enumerate(aggregates):
        e = experiment_info[i]
        unique_key = f"{e['method_name']}_{i}"
        updated_agg = {
            **agg,
            'method': unique_key,
            'display_name': e['method_name']  # Keep original name for display
        }
        updated_aggregates.append(updated_agg)

    label = "tab:search-target-metrics"
    metric_display_names = {
        'target_avg_exact_match': 'Avg. match',
        'target_avg_round_trip': 'Avg. RT',
        'target_avg_rxn_type_match': 'Avg. rxn type match',
        # 'target_avg_tanimoto_to_target': 'Avg. TA to target',
        # 'target_avg_tanimoto_to_sm': 'Avg. TA to sm',
        'target_avg_rxn_name_match': 'Avg. name',
    }
    metric_display_names_line2 = {
        'avg_targets_with_exact_match_route': r'match ($\uparrow$)',
        'target_avg_round_trip': r'RT ($\uparrow$)',
        'target_avg_rxn_type_match': r'type ($\uparrow$)',
        'target_avg_rxn_name_match': r'name ($\uparrow$)',
    }
    bold_best = {
        'target_avg_exact_match': 'high',
        'target_avg_round_trip': 'high',
        'target_avg_rxn_type_match': 'high',
        # 'target_avg_tanimoto_to_target': 'high',
        # 'target_avg_tanimoto_to_sm': 'high',
        'target_avg_rxn_name_match': 'high',
    }
    metrics = [
        'target_avg_exact_match',
        'target_avg_round_trip',
        'target_avg_rxn_type_match',
        # 'target_avg_tanimoto_to_target',
        # 'target_avg_tanimoto_to_sm',
        'target_avg_rxn_name_match',
    ]
    # Or pass directly to your latex table generator
    latex_table = generate_latex_table(
        experiment_dirs=experiment_info,  # Not needed
        results=updated_aggregates,
        metrics=metrics,
        method_names=method_names,
        method_categories=method_categories,
        caption=caption,
        label=label,
        bold_best=bold_best,
        metric_display_names=metric_display_names,
        metric_display_names_line2=metric_display_names_line2,
        decimal_places=2,
        highlight_per_group=highlight_per_group,
        highlight_methods=highlight_methods,
        highlight_color=highlight_color,
    )
    if save_table:
        latex_output_path = os.path.join(
            PROJECT_ROOT,
            'paper',
            'iclr2026',
            'tables',
            table_name
        )
        save_latex_table(
            latex_table=latex_table,
            output_path=latex_output_path,
            standalone=False
        )
    return latex_table

def generate_latex_by_class_analysis_table(
    experiment_dirs: List[str],
    metrics: List[str],
    method_names: List[str],
    reaction_types: List[str],
    caption: str = "Sample quality in synthesis planning",
    label: str = "tab:results",
    metric_display_names: Optional[Dict[str, str]] = None,
    metric_display_names_line2: Optional[Dict[str, str]] = None,
    reaction_type_display_names: Optional[Dict[str, str]] = None,
    decimal_places: int = 2,
    bold_best: Optional[Dict[str, str]] = None,
    results: Optional[List[Dict]] = None,
    method_categories: Optional[Dict[str, str]] = None,
    method_groups: Optional[Dict[str, str]] = None,
    use_siunitx: bool = False,
    font_size: str = "small",
    tabcolsep: Optional[str] = "4pt",
    group_header_spacing: str = "2pt",
    group_separation: str = "4pt",
    highlight_per_group: bool = True,
    highlight_methods: Optional[List[str]] = None,
    highlight_color: str = "highlightgreen",
    use_full_width: bool = False,
    double_column_span: bool = False,
    template_superscript: str = "$^\\mathcal{T}$"
) -> str:
    """
    Generate a LaTeX table with reaction_types as top-level grouped columns,
    each subdivided into metric subcolumns.

    Layout:
                      |  Reaction Type 1          |  Reaction Type 2          | ...
        Method        | R.Trip  Avg.Class  Top-50  | R.Trip  Avg.Class  Top-50 | ...

    Args:
        reaction_types: List of reaction type keys (e.g., ["1", "2", "6", "10"]).
        reaction_type_display_names: Optional mapping from reaction type key to display name.
            e.g. {"1": "Type 1", "2": "Type 2", ...}
        metrics: List of 3 metric keys. Results should contain keys like
            "{reaction_type}_{metric}" for each combination.
            e.g. if reaction_types=["1","2"] and metrics=["round_trip","avg_class","top50"],
            then results should have keys "1_round_trip", "1_avg_class", "1_top50", etc.
        bold_best: Dict mapping metric name -> "high" or "low" for best-value highlighting.
            Applied per-metric across all reaction types (or per-group if highlight_per_group).
    """
    if len(experiment_dirs) != len(method_names):
        raise ValueError("Number of experiment directories must match number of method names")

    n_metrics = len(metrics)
    n_rtypes = len(reaction_types)
    n_data_cols = n_metrics * n_rtypes

    # Initialization of defaults
    metric_display_names = metric_display_names or {k: k for k in metrics}
    metric_display_names_line2 = metric_display_names_line2 or {k: '' for k in metrics}
    reaction_type_display_names = reaction_type_display_names or {rt: rt for rt in reaction_types}
    method_categories = method_categories or {name: 'N.T.' for name in method_names}
    method_groups = method_groups or {name: None for name in method_names}
    highlight_methods = highlight_methods or []

    if results is None:
        results = []
    results = [
        {
            **r,
            'category': method_categories.get(r['method'], None),
            'group': method_groups.get(r['method'], None),
            'display_name': r.get('display_name', r['method'])
        }
        for r in results
    ]

    # Build composite keys: "rt_metric" for each (reaction_type, metric) pair
    composite_keys = []
    for rt in reaction_types:
        for m in metrics:
            composite_keys.append(f"{rt}_{m}")

    # --- Table Layout Configuration ---
    main_env = "table*" if double_column_span else "table"
    if use_full_width:
        table_env = "tabularx"
        width_spec = "{\\textwidth}" if double_column_span else "{\\columnwidth}"
        current_tabcolsep = "2pt"
        col_spec = "@{}X" + "c" * n_data_cols + "@{}"
    else:
        table_env = "tabular"
        width_spec = ""
        col_spec = "l" + "c" * n_data_cols
        current_tabcolsep = tabcolsep

    # --- Header Construction ---
    # Line 0 (top): reaction type names spanning n_metrics columns each
    # We use \cmidrule to underline each group
    header_line0_parts = [""]  # empty cell for Method column
    cmidrule_parts = []
    col_idx = 2  # columns are 1-indexed; col 1 is Method
    for rt in reaction_types:
        rt_display = reaction_type_display_names.get(rt, rt)
        header_line0_parts.append(
            f"\\multicolumn{{{n_metrics}}}{{c}}{{{rt_display}}}"
        )
        end_col = col_idx + n_metrics - 1
        cmidrule_parts.append(f"\\cmidrule(lr){{{col_idx}-{end_col}}}")
        col_idx = end_col + 1

    header_line0 = ' & '.join(header_line0_parts) + ' \\\\'
    cmidrule_line = ' '.join(cmidrule_parts)

    # Line 1 & Line 2: metric names (repeated for each reaction type)
    # Two-line metric headers
    header_line1_cols = ['']  # Method column (already in line 0 conceptually)
    header_line2_cols = ['']
    for _rt in reaction_types:
        for m in metrics:
            line1 = metric_display_names.get(m, m)
            line2 = metric_display_names_line2.get(m, '')
            if line2:
                header_line1_cols.append(line1)
                header_line2_cols.append(line2)
            else:
                header_line1_cols.append(f"\\multirow{{2}}{{*}}{{{line1}}}")
                header_line2_cols.append('')

    header_line1 = ' & '.join(header_line1_cols) + ' \\\\'
    header_line2 = ' & '.join(header_line2_cols) + ' \\\\'

    # --- Best values calculation ---
    def compute_best_values(results_subset, composite_keys, bold_best, decimal_places):
        """Compute best and second-best for each composite key."""
        best_v, second_best_v = {}, {}
        if bold_best:
            for ck in composite_keys:
                # Extract the base metric name (after the reaction_type prefix)
                base_metric = '_'.join(ck.split('_')[1:])
                if base_metric in bold_best:
                    values = [
                        r[ck] for r in results_subset
                        if ck in r and r[ck] is not None and isinstance(r[ck], (int, float))
                    ]
                    if values:
                        rounded = [round(v, decimal_places) for v in values]
                        unique = sorted(set(rounded), reverse=(bold_best[base_metric] == 'high'))
                        best_v[ck] = unique[0]
                        if len(unique) >= 2:
                            second_best_v[ck] = unique[1]
        return best_v, second_best_v

    if highlight_per_group and bold_best:
        groups = {}
        for r in results:
            groups.setdefault(r['group'], []).append(r)
        group_best = {
            k: compute_best_values(v, composite_keys, bold_best, decimal_places)
            for k, v in groups.items()
        }
    else:
        g_best, g_second = compute_best_values(results, composite_keys, bold_best, decimal_places)

    # --- Row Generation ---
    data_lines = []
    current_group, is_first_group = None, True
    num_cols = 1 + n_data_cols

    for result in results:
        # Group headers
        if result['group'] != current_group and result['group'] is not None:
            if not is_first_group and data_lines:
                data_lines[-1] = data_lines[-1].replace(' \\\\', f' \\\\[{group_separation}]')
            data_lines.append(
                f"    \\multicolumn{{{num_cols}}}{{l}}"
                f"{{\\textit{{{result['group']}}}}} \\\\[{group_header_spacing}]"
            )
            current_group, is_first_group = result['group'], False

        best_v, second_v = (
            group_best[result['group']]
            if highlight_per_group and bold_best
            else (g_best, g_second)
        )

        # Format each value
        values = []
        for ck in composite_keys:
            val = result.get(ck, None)
            if val is None:
                values.append('{--}' if use_siunitx else '--')
            elif isinstance(val, (int, float)):
                formatted_val = f"{val:.{decimal_places}f}"
                rounded_val = round(val, decimal_places)
                is_best = (ck in best_v and round(best_v[ck], decimal_places) == rounded_val)
                is_second = (ck in second_v and round(second_v[ck], decimal_places) == rounded_val)

                if use_siunitx:
                    content = (
                        f"{{\\bfseries {formatted_val}}}" if is_best
                        else (f"{{\\underline{{{formatted_val}}}}}" if is_second
                              else formatted_val)
                    )
                else:
                    content = (
                        f"\\textbf{{{formatted_val}}}" if is_best
                        else (f"\\underline{{{formatted_val}}}" if is_second
                              else formatted_val)
                    )
                values.append(content)
            else:
                values.append(str(val))

        indent = "\\quad " if current_group is not None else ""
        should_highlight = any(
            re.search(pattern, result['display_name']) or re.search(pattern, result['method'])
            for pattern in highlight_methods
        )
        row_prefix = f"    \\rowcolor{{{highlight_color}}}\n" if should_highlight else ""

        display_name = result['display_name']
        is_template = result['category'] == 'T'
        if is_template and template_superscript:
            display_name = f"{display_name}{template_superscript}"

        data_lines.append(
            f"{row_prefix}    {indent}{display_name} & "
            + ' & '.join(values) + ' \\\\'
        )

    # --- Formatting Preamble ---
    format_commands = [f"\\{font_size}"] if font_size != "normal" else []
    if current_tabcolsep:
        format_commands.append(f"\\setlength{{\\tabcolsep}}{{{current_tabcolsep}}}")
    format_preamble = "\n".join(format_commands) + ("\n" if format_commands else "")

    return f"""\\begin{{{main_env}}}[htb!]
\\caption{{{caption}}}
\\label{{{label}}}
\\centering
{format_preamble}\\begin{{{table_env}}}{width_spec}{{{col_spec}}}
    \\toprule
    {header_line0}
    {cmidrule_line}
    {header_line1}
    {header_line2}
    \\midrule
{chr(10).join(data_lines)}
    \\bottomrule
\\end{{{table_env}}}
\\end{{{main_env}}}"""


def generate_latex_table(
    experiment_dirs: List[str],
    metrics: List[str],
    method_names: List[str],
    caption: str = "Sample quality in synthesis planning",
    label: str = "tab:results",
    metric_display_names: Optional[Dict[str, str]] = None,
    metric_display_names_line2: Optional[Dict[str, str]] = None,
    decimal_places: int = 2,
    bold_best: Optional[Dict[str, str]] = None,
    results: Optional[List[Dict]] = None,
    method_categories: Optional[Dict[str, str]] = None,
    method_groups: Optional[Dict[str, str]] = None,
    use_siunitx: bool = False,
    font_size: str = "small",
    tabcolsep: Optional[str] = "4pt",
    group_header_spacing: str = "2pt",
    group_separation: str = "4pt",
    highlight_per_group: bool = True,
    highlight_methods: Optional[List[str]] = None,
    highlight_color: str = "highlightgreen",
    use_full_width: bool = False,
    double_column_span: bool = False,
    # New parameter for template superscript
    template_superscript: str = "$^\\mathcal{T}$"
) -> str:
    """
    Generate a LaTeX table for manual synthesis metrics.
    
    Args:
        use_full_width: If True, uses tabular* spanning \columnwidth with @{\extracolsep{\fill}}.
        template_superscript: Superscript to add to template-based method names (e.g., "$^\\mathcal{T}$").
                              Set to None or "" to disable.
    """
    if len(experiment_dirs) != len(method_names):
        raise ValueError("Number of experiment directories must match number of method names")
    # Initialization of defaults
    metric_display_names = metric_display_names or {k: k for k in metrics}
    metric_display_names_line2 = metric_display_names_line2 or {k: '' for k in metrics}
    method_categories = method_categories or {name: 'N.T.' for name in method_names}
    method_groups = method_groups or {name: None for name in method_names}
    highlight_methods = highlight_methods or []
    if results is None:
        results = []
    results = [
        {
            **r,
            'category': method_categories.get(r['method'], None),
            'group': method_groups.get(r['method'], None),
            'display_name': r.get('display_name', r['method'])
        }
        for r in results
    ]
    # --- Table Layout Configuration ---
    main_env = "table*" if double_column_span else "table"
    if use_full_width:
        table_env = "tabularx"
        width_spec = "{\\columnwidth}"
        current_tabcolsep = "2pt"
        # Removed one 'c' column (was for Temp.)
        col_spec = "@{}Xc" + "c" * len(metrics) + "@{}"
    else:
        table_env = "tabular"
        width_spec = ""
        # Removed one 'c' column (was for Temp.)
        col_spec = "l" + "c" * len(metrics)
        current_tabcolsep = tabcolsep
    # Header Construction - removed 'Temp.' column
    header_line1_cols, header_line2_cols = ['Method'], ['']
    for m in metrics:
        line1, line2 = metric_display_names.get(m, m), metric_display_names_line2.get(m, '')
        if line2:
            header_line1_cols.append(line1)
            header_line2_cols.append(line2)
        else:
            header_line1_cols.append(f"\\multirow{{2}}{{*}}{{{line1}}}")
            header_line2_cols.append('')
    header_line1 = ' & '.join(header_line1_cols) + ' \\\\'
    header_line2 = ' & '.join(header_line2_cols) + ' \\\\'
    # --- Logical processing (Best values calculation) ---
    def compute_best_values(results_subset, metrics, bold_best, decimal_places):
        best_v, second_best_v = {}, {}
        if bold_best:
            for metric in metrics:
                if metric in bold_best:
                    values = [r[metric] for r in results_subset if r.get(metric) is not None and isinstance(r.get(metric), (int, float))]
                    if values:
                        rounded = [round(v, decimal_places) for v in values]
                        unique = sorted(set(rounded), reverse=(bold_best[metric] == 'high'))
                        best_v[metric] = unique[0]
                        if len(unique) >= 2: second_best_v[metric] = unique[1]
        return best_v, second_best_v
    if highlight_per_group and bold_best:
        groups = {}
        for r in results:
            groups.setdefault(r['group'], []).append(r)
        group_best = {k: compute_best_values(v, metrics, bold_best, decimal_places) for k, v in groups.items()}
    else:
        g_best, g_second = compute_best_values(results, metrics, bold_best, decimal_places)
    # Row Generation
    data_lines = []
    current_group, is_first_group = None, True
    num_cols = 1 + len(metrics)  # Changed from 2 + len(metrics)
    for result in results:
        if result['group'] != current_group and result['group'] is not None:
            if not is_first_group and data_lines:
                data_lines[-1] = data_lines[-1].replace(' \\\\', f' \\\\[{group_separation}]')
            data_lines.append(f"    \\multicolumn{{{num_cols}}}{{l}}{{\\textit{{{result['group']}}}}} \\\\[{group_header_spacing}]")
            current_group, is_first_group = result['group'], False
        best_v, second_v = group_best[result['group']] if highlight_per_group and bold_best else (g_best, g_second)
        values = []
        for metric in metrics:
            val = result.get(metric)
            if val is None:
                values.append('{--}' if use_siunitx else '--')
            elif isinstance(val, (int, float)):
                formatted_val = f"{val:.{decimal_places}f}"
                rounded_val = round(val, decimal_places)
                is_best = (metric in best_v and round(best_v[metric], decimal_places) == rounded_val)
                is_second = (metric in second_v and round(second_v[metric], decimal_places) == rounded_val)
                
                content = f"\\textbf{{{formatted_val}}}" if is_best else (f"\\underline{{{formatted_val}}}" if is_second else formatted_val)
                if use_siunitx: content = f"{{\\bfseries {formatted_val}}}" if is_best else (f"{{\\underline{{{formatted_val}}}}}" if is_second else formatted_val)
                values.append(content)
            else:
                values.append(str(val))
        indent = "\\quad " if current_group is not None else ""
        should_highlight = any(
            re.search(pattern, result['display_name']) or re.search(pattern, result['method'])
            for pattern in highlight_methods
        )
        row_prefix = f"    \\rowcolor{{{highlight_color}}}\n" if should_highlight else ""
        # Add superscript for template-based methods
        display_name = result['display_name']
        is_template = result['category'] == 'T'  # Adjust this condition as needed
        if is_template and template_superscript:
            display_name = f"{display_name}{template_superscript}"
        # Removed the category column from the row
        data_lines.append(f"{row_prefix}    {indent}{display_name} & " + ' & '.join(values) + ' \\\\')
    # Formatting Preamble
    format_commands = [f"\\{font_size}"] if font_size != "normal" else []
    if current_tabcolsep:
        format_commands.append(f"\\setlength{{\\tabcolsep}}{{{current_tabcolsep}}}")
    format_preamble = "\n".join(format_commands) + ("\n" if format_commands else "")
    return f"""\\begin{{{main_env}}}[htb!]
\\caption{{{caption}}}
\\label{{{label}}}
\\centering
{format_preamble}\\begin{{{table_env}}}{width_spec}{{{col_spec}}}
    \\toprule
    {header_line1}
    {header_line2}
    \\midrule
{chr(10).join(data_lines)}
    \\bottomrule
\\end{{{table_env}}}
\\end{{{main_env}}}"""

def generate_latex_table_old(
    experiment_dirs: List[str],
    metrics: List[str],
    method_names: List[str],
    caption: str = "Sample quality in synthesis planning",
    label: str = "tab:results",
    metric_display_names: Optional[Dict[str, str]] = None,
    metric_display_names_line2: Optional[Dict[str, str]] = None,
    decimal_places: int = 2,
    bold_best: Optional[Dict[str, str]] = None,
    results: Optional[List[Dict]] = None,
    method_categories: Optional[Dict[str, str]] = None,
    method_groups: Optional[Dict[str, str]] = None,
    use_siunitx: bool = False,
    font_size: str = "small",
    tabcolsep: Optional[str] = "4pt",
    group_header_spacing: str = "2pt",
    group_separation: str = "4pt",
    highlight_per_group: bool = True,
    highlight_methods: Optional[List[str]] = None,
    highlight_color: str = "highlightgreen",
    # New parameter for layout choice
    use_full_width: bool = False,
    double_column_span: bool = False
) -> str:
    """
    Generate a LaTeX table for manual synthesis metrics.
    
    Args:
        use_full_width: If True, uses tabular* spanning \columnwidth with @{\extracolsep{\fill}}.
                       Ideal for double-column papers.
    """
    if len(experiment_dirs) != len(method_names):
        raise ValueError("Number of experiment directories must match number of method names")
    
    # Initialization of defaults
    metric_display_names = metric_display_names or {k: k for k in metrics}
    metric_display_names_line2 = metric_display_names_line2 or {k: '' for k in metrics}
    method_categories = method_categories or {name: 'N.T.' for name in method_names}
    method_groups = method_groups or {name: None for name in method_names}
    highlight_methods = highlight_methods or []

    # Result collection (omitted logic for brevity, assuming 'results' is populated)
    if results is None:
        results = [] # ... (keep your existing CSV loading logic here)

    results = [
        {
            **r,
            'category': method_categories.get(r['method'], None),
            'group': method_groups.get(r['method'], None),
            'display_name': r.get('display_name', r['method'])
        }
        for r in results
    ]
    # --- Table Layout Configuration ---
    main_env = "table*" if double_column_span else "table"
    if use_full_width:
        table_env = "tabularx"
        width_spec = "{\\columnwidth}"
        # We use a small base tabcolsep so columns don't touch
        current_tabcolsep = "2pt"
        # The '@{\extracolsep{\fill}}' tells LaTeX to put all extra space BETWEEN columns
        # {@{}lXcccc@{}}
        col_spec = "@{}lX" + "c" * (1 + len(metrics)) + "@{}"
    else:
        table_env = "tabular"
        width_spec = ""
        col_spec = "lc" + "c" * len(metrics)
        current_tabcolsep = tabcolsep
    # Header Construction
    header_line1_cols, header_line2_cols = ['Method', 'Temp.'], ['', '']
    for m in metrics:
        line1, line2 = metric_display_names.get(m, m), metric_display_names_line2.get(m, '')
        if line2:
            header_line1_cols.append(line1)
            header_line2_cols.append(line2)
        else:
            header_line1_cols.append(f"\\multirow{{2}}{{*}}{{{line1}}}")
            header_line2_cols.append('')
    header_line1 = ' & '.join(header_line1_cols) + ' \\\\'
    header_line2 = ' & '.join(header_line2_cols) + ' \\\\'
    # --- Logical processing (Best values calculation) ---
    def compute_best_values(results_subset, metrics, bold_best, decimal_places):
        best_v, second_best_v = {}, {}
        if bold_best:
            for metric in metrics:
                if metric in bold_best:
                    values = [r[metric] for r in results_subset if r.get(metric) is not None and isinstance(r.get(metric), (int, float))]
                    if values:
                        rounded = [round(v, decimal_places) for v in values]
                        unique = sorted(set(rounded), reverse=(bold_best[metric] == 'high'))
                        best_v[metric] = unique[0]
                        if len(unique) >= 2: second_best_v[metric] = unique[1]
        return best_v, second_best_v
    if highlight_per_group and bold_best:
        groups = {}
        for r in results:
            groups.setdefault(r['group'], []).append(r)
        group_best = {k: compute_best_values(v, metrics, bold_best, decimal_places) for k, v in groups.items()}
    else:
        g_best, g_second = compute_best_values(results, metrics, bold_best, decimal_places)
    # Row Generation
    data_lines = []
    current_group, is_first_group = None, True
    num_cols = 2 + len(metrics)
    for result in results:
        if result['group'] != current_group and result['group'] is not None:
            if not is_first_group and data_lines:
                data_lines[-1] = data_lines[-1].replace(' \\\\', f' \\\\[{group_separation}]')
            data_lines.append(f"    \\multicolumn{{{num_cols}}}{{l}}{{\\textit{{{result['group']}}}}} \\\\[{group_header_spacing}]")
            current_group, is_first_group = result['group'], False
        best_v, second_v = group_best[result['group']] if highlight_per_group and bold_best else (g_best, g_second)
        values = []
        for metric in metrics:
            val = result.get(metric)
            if val is None:
                values.append('{--}' if use_siunitx else '--')
            elif isinstance(val, (int, float)):
                formatted_val = f"{val:.{decimal_places}f}"
                rounded_val = round(val, decimal_places)
                is_best = (metric in best_v and round(best_v[metric], decimal_places) == rounded_val)
                is_second = (metric in second_v and round(second_v[metric], decimal_places) == rounded_val)
                
                content = f"\\textbf{{{formatted_val}}}" if is_best else (f"\\underline{{{formatted_val}}}" if is_second else formatted_val)
                if use_siunitx: content = f"{{\\bfseries {formatted_val}}}" if is_best else (f"{{\\underline{{{formatted_val}}}}}" if is_second else formatted_val)
                values.append(content)
            else:
                values.append(str(val))
        indent = "\\quad " if current_group is not None else ""
        #should_highlight = result['display_name'] in highlight_methods or result['method'] in highlight_methods
        should_highlight = any(
            re.search(pattern, result['display_name']) or re.search(pattern, result['method'])
            for pattern in highlight_methods
        )
        row_prefix = f"    \\rowcolor{{{highlight_color}}}\n" if should_highlight else ""
        data_lines.append(f"{row_prefix}    {indent}{result['display_name']} & {result['category']} & " + ' & '.join(values) + ' \\\\')
    # Formatting Preamble
    format_commands = [f"\\{font_size}"] if font_size != "normal" else []
    if current_tabcolsep:
        format_commands.append(f"\\setlength{{\\tabcolsep}}{{{current_tabcolsep}}}")
    format_preamble = "\n".join(format_commands) + ("\n" if format_commands else "")
    return f"""\\begin{{{main_env}}}[htb!]
\\caption{{{caption}}}
\\label{{{label}}}
\\centering
{format_preamble}\\begin{{{table_env}}}{width_spec}{{{col_spec}}}
    \\toprule
    {header_line1}
    {header_line2}
    \\midrule
{chr(10).join(data_lines)}
    \\bottomrule
\\end{{{table_env}}}
\\end{{{main_env}}}"""

def generate_latex_table_without_trained_on(
    experiment_dirs: List[str],
    metrics: List[str],
    method_names: List[str],
    caption: str = "Sample quality in synthesis planning",
    label: str = "tab:results",
    metric_display_names: Optional[Dict[str, str]] = None,
    metric_display_names_line2: Optional[Dict[str, str]] = None,  # Second line of header
    decimal_places: int = 2,
    bold_best: Optional[Dict[str, str]] = None,
    results: Optional[List[Dict]] = None,
    method_categories: Optional[Dict[str, str]] = None,
    exact_match_metrics: Optional[List[str]] = None,
    use_siunitx: bool = False,  # For better number alignment
) -> str:
    '''
    Helper function to generate a latex table for the results without trained on.
    Args:
        experiment_dirs: List of experiment directories
        metrics: List of metrics to display
        method_names: List of method names
        caption: Caption for the table
        label: Label for the table
        metric_display_names: Dictionary of metric display names
        metric_display_names_line2: Dictionary of metric display names for the second line
    '''
    if len(experiment_dirs) != len(method_names):
        raise ValueError("Number of experiment directories must match number of method names")
    # Default display names if not provided
    if metric_display_names is None:
        metric_display_names = {k: k for k in metrics}
    # Default second line (empty for single-line headers)
    print(metric_display_names_line2)
    if metric_display_names_line2 is None:
        metric_display_names_line2 = {k: '' for k in metrics}
    # Default categories if not provided
    if method_categories is None:
        method_categories = {name: 'N.T.' for name in method_names}
    col_spec = 'lc' + 'c' * len(metrics)
    # Build two-line header
    header_line1_cols = ['Method', 'Temp.']
    header_line2_cols = ['', '']
    for m in metrics:
        line1 = metric_display_names.get(m, m)
        line2 = metric_display_names_line2.get(m, '')
        #print(line1, line2)
        if line2:
            # Two-line header
            header_line1_cols.append(line1)
            header_line2_cols.append(line2)
        else:
            # Single-line header (use multirow)
            header_line1_cols.append(f"\\multirow{{2}}{{*}}{{{line1}}}")
            header_line2_cols.append('')
    header_line1 = ' & '.join(header_line1_cols) + ' \\\\'
    header_line2 = ' & '.join(header_line2_cols) + ' \\\\'
    # Find best and second-best values for each metric
    best_values = {}
    second_best_values = {}
    if bold_best:
        for metric in metrics:
            if metric in bold_best:
                values = [
                    #r[metric] for r in results_sorted
                    r[metric] for r in results
                    if r.get(metric) is not None and isinstance(r.get(metric), (int, float))
                ]
                if len(values) >= 1:
                    rounded_values = [round(v, decimal_places) for v in values]
                    unique_values = sorted(set(rounded_values), reverse=bold_best[metric]=='high')
                    best_values[metric] = unique_values[0]
                    if len(unique_values) >= 2:
                        second_best_values[metric] = unique_values[1]
    # Generate data rows
    data_lines = []
    # Generate rows
    results = [
        {**r, 'category': method_categories.get(r['method'], 'N.T.')}
        for r in results
    ]
    for result in results:
        method = result['method']
        category = result['category']
        values = []
        for metric in metrics:
            val = result.get(metric)
            if val is None:
                values.append('{--}' if use_siunitx else '--')
            elif isinstance(val, (int, float)):
                formatted_val = f"{val:.{decimal_places}f}"
                rounded_val = round(val, decimal_places)
                is_best = (
                    metric in best_values and
                    round(best_values[metric], decimal_places) == rounded_val
                )
                is_second_best = (
                    metric in second_best_values and
                    round(second_best_values[metric], decimal_places) == rounded_val
                )
                if use_siunitx:
                    if is_best:
                        values.append(f"{{\\bfseries {formatted_val}}}")
                    elif is_second_best:
                        values.append(f"{{\\underline{{{formatted_val}}}}}")
                    else:
                        values.append(formatted_val)
                else:
                    if is_best:
                        values.append(f"\\textbf{{{formatted_val}}}")
                    elif is_second_best:
                        values.append(f"\\underline{{{formatted_val}}}")
                    else:
                        values.append(formatted_val)
            else:
                values.append(str(val))
        row = f" {method} & {category} & " + ' & '.join(values) + ' \\\\'
        data_lines.append(row)
    # Construct table
    latex_table = f"""\\begin{{table}}[htb!]
\\caption{{{caption}}}
\\label{{{label}}}
\\centering
\\begin{{tabular}}{{{col_spec}}}
    \\toprule
    {header_line1}
    {header_line2}
    \\midrule
{chr(10).join(data_lines)}
    \\bottomrule
\\end{{tabular}}
\\end{{table}}"""
    return latex_table

def save_latex_table(
    latex_table: str,
    output_path: str,
    standalone: bool = False
) -> None:
    """
    Save LaTeX table to a file.
    
    Args:
        latex_table: LaTeX table string to save
        output_path: Path where to save the .tex file
        standalone: If True, wraps table in a minimal standalone document
    """
    if standalone:
        content = f"""\\documentclass{{article}}
\\usepackage{{booktabs}}
\\usepackage{{makecell}}
\\begin{{document}}

{latex_table}

\\end{{document}}"""
    else:
        content = latex_table
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"LaTeX table saved to: {output_path}")

def generate_steering_ablation_table(
    method_data,
    method_order,
    guided_method,
    total_products,
    n_classes=11,
    caption='',
    label='',
    save_path=None,
    midrule_before=None,
):
    """
    Generate a LaTeX ablation table with steering success and rank efficiency metrics.

    Parameters
    ----------
    method_data : dict
        {method_name: DataFrame} with columns: product_smi, pred_class,
        ground_truth_class, sample_index, round_trip_accuracy, rxn_insight_NAME.
    method_order : list
        Method names in display order.
    guided_method : str
        Method name to bold in the table.
    total_products : int
        Total number of unique products.
    n_classes : int
        Number of reaction classes (default 11).
    caption : str
        Table caption.
    label : str
        Table label.
    save_path : str, optional
        Path to save the .tex file.
    midrule_before : str or list, optional
        Method name(s) before which to insert a \\midrule.

    Returns
    -------
    str
        LaTeX table string.
    """
    n_nongt = n_classes - 1
    total_pairs = total_products * n_nongt

    if isinstance(midrule_before, str):
        midrule_before = [midrule_before]
    elif midrule_before is None:
        midrule_before = []

    rows = []
    for method_name in method_order:
        df = method_data[method_name]
        offdiag = df[df['ground_truth_class'] != df['pred_class']]

        # Steering success: unique (product, pred_class) pairs
        steer_pairs = offdiag.groupby(['product_smi', 'pred_class']).ngroups
        steer_pct = steer_pairs / total_pairs * 100

        # +RXN-I: further requires RXN-Insight validation
        rxn_valid = offdiag[offdiag['rxn_insight_NAME'] != 'OtherReaction']
        rxn_pairs = rxn_valid.groupby(['product_smi', 'pred_class']).ngroups
        rxn_pct = rxn_pairs / total_pairs * 100

        # +RT: additionally requires round-trip accuracy
        rt_valid = offdiag[offdiag['round_trip_accuracy'] == 1.0]
        rt_pairs = rt_valid.groupby(['product_smi', 'pred_class']).ngroups
        rt_pct = rt_pairs / total_pairs * 100

        # Rank of first class-correct prediction per (product, target class)
        offdiag_sorted = offdiag.sort_values(['product_smi', 'sample_index'])
        first_ranks = offdiag_sorted.groupby(
            ['product_smi', 'pred_class']
        )['sample_index'].first()

        if len(first_ranks) > 0:
            mean_rank = first_ranks.mean() + 1  # display as 1-based
            top5_pct = (first_ranks < 5).mean() * 100
            top10_pct = (first_ranks < 10).mean() * 100
        else:
            mean_rank = float('nan')
            top5_pct = 0.0
            top10_pct = 0.0

        rows.append({
            'method': method_name,
            'steer': steer_pct,
            'rxni': rxn_pct,
            'rt': rt_pct,
            'mean_rank': mean_rank,
            'top5': top5_pct,
            'top10': top10_pct,
        })

    # --- Determine best and second-best value per column ---
    # Higher is better for all columns except mean_rank (lower is better)
    metric_keys = ['steer', 'rxni', 'rt', 'mean_rank', 'top5', 'top10']
    best = {}
    second_best = {}
    for key in metric_keys:
        vals = sorted(set(r[key] for r in rows),
                      reverse=(key != 'mean_rank'))
        best[key] = vals[0] if len(vals) >= 1 else None
        second_best[key] = vals[1] if len(vals) >= 2 else None

    # --- Build LaTeX ---
    lines = []
    lines.append(r'\captionof{table}{%')
    lines.append(f'  {caption}')
    lines.append(r'}')
    lines.append(f'\\label{{{label}}}')
    lines.append(r'\vspace{4pt}')
    lines.append(r'\centering')
    lines.append(r'\small')
    lines.append(r'\setlength{\tabcolsep}{5pt}')
    lines.append(r'\begin{tabular}{lcccccc}')
    lines.append(r'\toprule')
    lines.append(
        r'& \multicolumn{3}{c}{\textit{Steering success (\%)}} '
        r'& \multicolumn{3}{c}{\textit{Rank efficiency}} \\'
    )
    lines.append(r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}')
    lines.append(
        r'\textbf{Method} & \textbf{Steer.} & \textbf{+RXN-I} & \textbf{+RT} '
        r'& \textbf{Mean rank} & \textbf{Top-5 (\%)} & \textbf{Top-10 (\%)} \\'
    )
    lines.append(r'\midrule')

    for row in rows:
        method = row['method']

        if method in midrule_before:
            lines.append(r'\midrule')

        def _fmt(val, key, precision=1):
            s = f'{val:.{precision}f}'
            if val == best[key]:
                return f'\\textbf{{{s}}}'
            if val == second_best[key]:
                return f'\\underline{{{s}}}'
            return s

        def _fmt_rank(val):
            s = f'{val:.1f}'
            if val == best['mean_rank']:
                prefix = r'\phantom{0}' if val < 10 else ''
                return f'{prefix}\\textbf{{{s}}}'
            if val == second_best['mean_rank']:
                prefix = r'\phantom{0}' if val < 10 else ''
                return f'{prefix}\\underline{{{s}}}'
            return s

        is_guided = method == guided_method
        method_disp = f'\\textbf{{{method}}}' if is_guided else method
        row_prefix = r'\rowcolor{highlightgreen} ' if is_guided else ''
        line = (
            f'{row_prefix}{method_disp} & {_fmt(row["steer"], "steer")} & {_fmt(row["rxni"], "rxni")} '
            f'& {_fmt(row["rt"], "rt")} & {_fmt_rank(row["mean_rank"])} '
            f'& {_fmt(row["top5"], "top5")} & {_fmt(row["top10"], "top10")} \\\\'
        )
        lines.append(line)

    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')

    latex = '\n'.join(lines)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            f.write(latex)
        print(f'Table saved to {save_path}')

    return latex


def format_latex_row(method_name, metrics_dict, metrics_list):
    '''
    Format a latex row for a method.
    Args:
        method_name: Name of the method
        metrics_dict: Dictionary of metrics and their values
        metrics_list: List of metrics to display
    
    Returns:
        latex_row: Latex row string
    '''
    values = []
    for m in metrics_list:
        mean = metrics_dict[m]
        if m + '_std' in metrics_dict:
            std = metrics_dict[m + '_std']
            values.append(f"\\makecell{{{mean:.2f} \\\\ {{\\scriptsize $\\pm${std:.0e}}}}}")
        else:
            values.append(f"\\makecell{{{mean:.2f}}}")
    return f"{method_name} & " + " & ".join(values) + " \\\\"
