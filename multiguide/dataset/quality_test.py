"""
Sanity checks for classifier training data.
Run on sample datafiles (one per reaction type) to validate data quality
before generating partial sequences.

Usage:
    python sanity_checks.py --data_dir /path/to/sample_files/ --output_dir /path/to/reports/
    python sanity_checks.py --data_files file1.csv file2.csv --output_dir /path/to/reports/
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from multiguide.dataset.helpers import clear_atom_map


def run_sanity_checks(df, report, expected_augs=3, min_samples=10):
    """Run all sanity checks on a dataframe."""
    report.add_stat("Total rows", len(df))
    report.add_stat("Unique canonical products", df["cano_product"].nunique())
    report.add_stat(
        "Unique canonical predicted reactants", df["cano_pred_reactant"].nunique()
    )

    check_unique_class_per_product(df, report)
    check_canonicalization_diversity(df, report, expected_augs=expected_augs)
    check_augmentations_are_distinct(df, report)
    check_samples_per_augmentation(df, report, min_expected=min_samples)
    check_reaction_type_coverage(df, report)
    check_class_balance(df, report)
    check_sample_validity_rate(df, report)
    check_label_consistency_across_augmentations(df, report)

class SanityCheckReport:
    """Accumulates check results and produces a structured report."""

    def __init__(self):
        self.checks = []
        self.warnings = []
        self.stats = {}

    def add_check(self, name, passed, detail=""):
        status = "PASS" if passed else "FAIL"
        self.checks.append({"name": name, "status": status, "detail": detail})
        if not passed:
            self.warnings.append(f"FAIL: {name} — {detail}")

    def add_warning(self, name, detail):
        self.warnings.append(f"WARNING: {name} — {detail}")
        self.checks.append({"name": name, "status": "WARN", "detail": detail})

    def add_stat(self, name, value):
        self.stats[name] = value

    def summary(self):
        lines = []
        lines.append("=" * 70)
        lines.append(f"SANITY CHECK REPORT — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 70)

        lines.append("\n--- CHECKS ---")
        for c in self.checks:
            lines.append(f"  [{c['status']}] {c['name']}")
            if c["detail"]:
                for detail_line in str(c["detail"]).split("\n"):
                    lines.append(f"         {detail_line}")

        lines.append("\n--- STATISTICS ---")
        for name, value in self.stats.items():
            lines.append(f"  {name}:")
            if isinstance(value, pd.Series):
                for idx, val in value.items():
                    lines.append(f"    {idx}: {val}")
            elif isinstance(value, dict):
                for k, v in value.items():
                    lines.append(f"    {k}: {v}")
            else:
                lines.append(f"    {value}")

        if self.warnings:
            lines.append("\n--- WARNINGS ---")
            for w in self.warnings:
                lines.append(f"  {w}")

        n_pass = sum(1 for c in self.checks if c["status"] == "PASS")
        n_fail = sum(1 for c in self.checks if c["status"] == "FAIL")
        n_warn = sum(1 for c in self.checks if c["status"] == "WARN")
        lines.append(f"\nSummary: {n_pass} passed, {n_fail} failed, {n_warn} warnings")
        lines.append("=" * 70)
        return "\n".join(lines)


def canonicalize_columns(df):
    """Add canonical SMILES columns. Modifies df in place."""
    df["cano_product"] = df["product_smi"].apply(clear_atom_map)
    df["cano_reactant"] = df["true_reactants"].apply(clear_atom_map)
    df["cano_pred_reactant"] = df["reactant_predictions"].apply(clear_atom_map)
    return df


def check_unique_class_per_product(df, report):
    """Each canonical product should map to exactly one ground-truth class."""
    classes_per_product = df.groupby("cano_product")["ground_truth_class"].nunique()
    violations = classes_per_product[classes_per_product > 1]
    report.add_check(
        "Unique ground-truth class per canonical product",
        len(violations) == 0,
        f"{len(violations)} products have multiple classes" if len(violations) > 0 else "",
    )
    if len(violations) > 0:
        report.add_stat(
            "10 first products with multiple ground-truth classes",
            violations.head(10).to_dict(),
        )


def check_canonicalization_diversity(df, report, expected_augs=3):
    """Each canonical product should have the expected number of distinct augmentations."""
    augs_per_product = df.groupby("cano_product")["product_smi"].nunique()

    has_expected = (augs_per_product == expected_augs).sum()
    has_fewer = (augs_per_product < expected_augs).sum()
    has_more = (augs_per_product > expected_augs).sum()

    report.add_check(
        f"Each product has {expected_augs} distinct canonicalizations",
        has_fewer == 0 and has_more == 0,
        f"{has_expected} correct, {has_fewer} fewer, {has_more} more",
    )
    report.add_stat(
        "Canonicalizations per product distribution",
        augs_per_product.value_counts().sort_index(),
    )


def check_augmentations_are_distinct(df, report):
    """For each product, the augmented product_smi strings should differ."""
    def all_distinct(group):
        smis = group["product_smi"].unique()
        return len(smis) == len(group["product_smi"].drop_duplicates())

    # Check that true_reactants also differ across augmentations
    reactants_per_aug = df.groupby(["cano_product", "product_smi"])["true_reactants"].first()
    reactants_per_product = reactants_per_aug.groupby(level="cano_product")
    n_same_reactants = 0
    for product, group in reactants_per_product:
        if group.nunique() < len(group):
            n_same_reactants += 1

    report.add_check(
        "Augmented true_reactants differ across canonicalizations",
        n_same_reactants == 0,
        f"{n_same_reactants} products have identical true_reactants across augmentations"
        if n_same_reactants > 0
        else "",
    )


def check_samples_per_augmentation(df, report, min_expected=10):
    """Check the number of valid samples per (product, augmentation) pair."""
    samples_per_aug = df.groupby(["cano_product", "product_smi"]).size()
    report.add_stat(
        "Samples per augmentation",
        {
            "mean": f"{samples_per_aug.mean():.1f}",
            "median": f"{samples_per_aug.median():.1f}",
            "min": f"{samples_per_aug.min()}",
            "max": f"{samples_per_aug.max()}",
            "std": f"{samples_per_aug.std():.1f}",
        },
    )
    low_sample_augs = (samples_per_aug < min_expected).sum()
    report.add_check(
        f"All augmentations have >= {min_expected} valid samples",
        low_sample_augs == 0,
        f"{low_sample_augs} augmentations have fewer than {min_expected} samples"
        if low_sample_augs > 0
        else "",
    )


def check_reaction_type_coverage(df, report):
    """How many distinct reaction types appear in samples per product."""
    # Requires a column for the predicted reaction type of each sample
    if "pred_class" not in df.columns:
        report.add_warning(
            "Reaction type coverage",
            "No 'pred_class' column found — skipping sample reaction type diversity check",
        )
        return

    types_per_product = df.groupby("cano_product")["pred_class"].nunique()
    report.add_stat(
        "Distinct reaction types per product in samples",
        {
            "mean": f"{types_per_product.mean():.2f}",
            "median": f"{types_per_product.median():.1f}",
            "min": f"{types_per_product.min()}",
            "max": f"{types_per_product.max()}",
        },
    )

    single_type = (types_per_product == 1).sum()
    total = len(types_per_product)
    report.add_stat(
        "Products with only 1 reaction type in samples",
        f"{single_type}/{total} ({100 * single_type / total:.1f}%)",
    )


def check_class_balance(df, report):
    """Distribution of ground-truth classes across products (not samples)."""
    products_per_class = df.groupby("ground_truth_class")["cano_product"].nunique()
    report.add_stat("Products per ground-truth class", products_per_class)

    total = products_per_class.sum()
    minority_threshold = total / len(products_per_class) * 0.1  # 10% of uniform
    underrepresented = products_per_class[products_per_class < minority_threshold]
    if len(underrepresented) > 0:
        report.add_warning(
            "Class imbalance",
            f"Classes {list(underrepresented.index)} have <{minority_threshold:.0f} products",
        )


def check_sample_validity_rate(df, report):
    """If there's a column tracking how many samples were generated vs kept."""
    if "n_generated" in df.columns:
        df_aug = df.groupby(["cano_product", "product_smi"]).agg(
            n_kept=("reactant_predictions", "size"),
            n_generated=("n_generated", "first"),
        )
        df_aug["keep_rate"] = df_aug["n_kept"] / df_aug["n_generated"]
        report.add_stat(
            "Sample retention rate (kept/generated)",
            {
                "mean": f"{df_aug['keep_rate'].mean():.2%}",
                "min": f"{df_aug['keep_rate'].min():.2%}",
                "max": f"{df_aug['keep_rate'].max():.2%}",
            },
        )
    else:
        report.add_stat(
            "Sample retention rate",
            "n_generated column not found — assuming 100 generated per augmentation",
        )
        samples_per_aug = df.groupby(["cano_product", "product_smi"]).size()
        report.add_stat(
            "Estimated retention rate (out of 100)",
            f"{samples_per_aug.mean():.1f}%",
        )


def check_label_consistency_across_augmentations(df, report):
    """
    For the same canonical product-reactant pair appearing under different
    augmentations, verify the reaction type label is consistent.
    """
    if "ground_truth_class" not in df.columns:
        return

    labels = df.groupby(["cano_product", "cano_pred_reactant"])["ground_truth_class"].nunique()
    inconsistent = labels[labels > 1]
    report.add_check(
        "Consistent reaction type labels across augmentations for same canonical pair",
        len(inconsistent) == 0,
        f"{len(inconsistent)} canonical product-reactant pairs have inconsistent labels"
        if len(inconsistent) > 0
        else "",
    )


