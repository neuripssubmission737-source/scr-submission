import hydra
import pandas as pd
import os
import sys
import numpy as np

from multiguide.helpers import PROJECT_ROOT
from multiguide.dataset.helpers import (
    smi_tokenizer,
    generate_partial_sequences_with_wrong_tokens,
    ratios,
    samples_per_bin,
)

# Similarity bin edges and centers for stratified subsampling
SIMILARITY_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
SIMILARITY_BIN_LABELS = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]

def load_augmented_data(config):
    path = os.path.join(
        PROJECT_ROOT,
        "data",
        config.classifier_guidance.dataset.data_dir,
        config.classifier_guidance.dataset.subset,
    )
    df = pd.read_csv(path)
    if "full_length" not in df.columns:
        df["full_length"] = df["reactant_predictions"].apply(
            lambda x: len(smi_tokenizer(x)[0].split(" "))
        )
    df["completion_ratio"] = 1.0
    return df

def load_frequency_vocab(dataset_name="uspto_50k"):
    path = os.path.join(
        PROJECT_ROOT, "data", dataset_name, "token_frequency", "token_frequency_all.csv"
    )
    return pd.read_csv(path)["token"].to_list()

def log_class_distribution(df, stage_name, class_col="property", wrong_token_class=11):
    """Log per-class counts at a pipeline stage, separating real vs wrong-token."""
    real = df[df[class_col] != wrong_token_class]
    wrong = df[df[class_col] == wrong_token_class]

    counts = real[class_col].value_counts().sort_index()
    total_real = len(real)
    total_wrong = len(wrong)

    print(f"\n{'='*60}")
    print(f"[CLASS DISTRIBUTION] {stage_name}")
    print(f"  Total: {len(df)}  (real: {total_real}, wrong-token: {total_wrong})")
    print(f"  Per-class (real only):")
    for cls, count in counts.items():
        pct = 100 * count / total_real if total_real > 0 else 0
        print(f"    Class {int(cls):>2}: {count:>10,}  ({pct:5.1f}%)")

    if total_real > 0:
        min_cls = counts.idxmin()
        max_cls = counts.idxmax()
        imbalance = counts.max() / counts.min() if counts.min() > 0 else float("inf")
        print(f"  Imbalance ratio (max/min): {imbalance:.1f}x "
              f"(class {int(max_cls)} / class {int(min_cls)})")
    print(f"{'='*60}\n")

    return counts


def log_class_seq_length_stats(df, stage_name, class_col="property",
                                length_col="full_length", wrong_token_class=11):
    """Log per-class average sequence length to diagnose partial-seq count skew."""
    real = df[df[class_col] != wrong_token_class]
    if length_col not in real.columns:
        print(f"[{stage_name}] Skipping length stats: '{length_col}' not in columns")
        return

    stats = real.groupby(class_col)[length_col].agg(["mean", "median", "std", "count"])
    print(f"\n[SEQ LENGTH STATS] {stage_name}")
    print(f"  {'Class':>6} {'Count':>10} {'Mean len':>10} {'Median':>10} {'Std':>10}")
    for cls, row in stats.iterrows():
        print(f"  {int(cls):>6} {int(row['count']):>10,} {row['mean']:>10.1f} "
              f"{row['median']:>10.1f} {row['std']:>10.1f}")
    print()


def log_similarity_distribution(df, stage_name, property_col="property",
                                 wrong_token_class=0,
                                 bins=None, bin_labels=None):
    """Log distribution of tanimoto similarity values at a pipeline stage."""
    if bins is None:
        bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    if bin_labels is None:
        bin_labels = [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(len(bins) - 1)]

    real = df[df[property_col] != wrong_token_class]
    wrong = df[df[property_col] == wrong_token_class]
    sim_vals = real[property_col].astype(float)

    print(f"\n{'='*60}")
    print(f"[SIMILARITY DISTRIBUTION] {stage_name}")
    print(f"  Total: {len(df):,}  (real: {len(real):,}, wrong-token: {len(wrong):,})")
    print(f"  Similarity stats: mean={sim_vals.mean():.3f}, "
          f"median={sim_vals.median():.3f}, std={sim_vals.std():.3f}")

    binned = pd.cut(sim_vals, bins=bins, labels=bin_labels, right=False)
    counts = binned.value_counts().sort_index()
    print(f"  Per-bin:")
    for label, count in counts.items():
        pct = 100 * count / len(real) if len(real) > 0 else 0
        print(f"    {label}: {count:>10,}  ({pct:5.1f}%)")
    print(f"{'='*60}\n")


def log_similarity_seq_length_stats(df, stage_name, property_col="property",
                                     length_col="full_length",
                                     wrong_token_class=0,
                                     bins=None, bin_labels=None):
    """Log per-similarity-bin average sequence length."""
    if bins is None:
        bins = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
    if bin_labels is None:
        bin_labels = [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(len(bins) - 1)]

    real = df[df[property_col] != wrong_token_class].copy()
    if length_col not in real.columns:
        print(f"[{stage_name}] Skipping length stats: '{length_col}' not in columns")
        return

    real["_sim_bin"] = pd.cut(
        real[property_col].astype(float), bins=bins, labels=bin_labels, right=False
    )
    stats = real.groupby("_sim_bin")[length_col].agg(["mean", "median", "std", "count"])
    print(f"\n[SEQ LENGTH BY SIMILARITY] {stage_name}")
    print(f"  {'Sim bin':>12} {'Count':>10} {'Mean len':>10} {'Median':>10} {'Std':>10}")
    for sim_bin, row in stats.iterrows():
        print(f"  {sim_bin:>12} {int(row['count']):>10,} {row['mean']:>10.1f} "
              f"{row['median']:>10.1f} {row['std']:>10.1f}")
    print()


# Similarity bin edges and centers for stratified subsampling
SIMILARITY_BINS = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
SIMILARITY_BIN_LABELS = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
COMPLETION_BINS = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
COMPLETION_BIN_LABELS = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]

def _check_column_completeness(df, wrong_token_class=0):
    """
    Check that no required columns have unexpected missing values.

    This catches data pipeline bugs like:
    - true_most_similar_reactants missing for wrong-token samples
    - Empty product strings from bad joins
    - NaN properties from failed tanimoto computation

    Returns a list of error messages (empty if all checks pass).
    """
    errors = []

    # Columns that must be non-null and non-empty for ALL rows
    always_required = ['reactant', 'product', 'full_length', 'completion_ratio']

    for col in always_required:
        if col not in df.columns:
            errors.append(f"Missing column: '{col}'")
            continue

        n_null = df[col].isna().sum()
        if n_null > 0:
            errors.append(f"'{col}' has {n_null} null values")

        # For string columns, also check for empty strings
        if df[col].dtype == object:
            n_empty = (df[col].astype(str).str.strip() == '').sum()
            if n_empty > 0:
                errors.append(f"'{col}' has {n_empty} empty strings")

    # 'property' must be non-null for all rows
    if 'property' in df.columns:
        n_null = df['property'].isna().sum()
        if n_null > 0:
            errors.append(f"'property' has {n_null} null values")
    else:
        errors.append("Missing column: 'property'")

    # 'true_most_similar_reactants' must be non-null and non-empty for ALL rows
    # (including wrong-token samples — this was the bug you caught)
    col = 'true_most_similar_reactants'
    if col in df.columns:
        n_null = df[col].isna().sum()
        n_empty = (df[col].astype(str).str.strip() == '').sum()
        if n_null > 0:
            errors.append(f"'{col}' has {n_null} null values")
        if n_empty > 0:
            # Show which rows are affected to help debug
            empty_mask = df[col].astype(str).str.strip() == ''
            sample_indices = df.index[empty_mask][:5].tolist()
            errors.append(
                f"'{col}' has {n_empty} empty strings "
                f"(first few indices: {sample_indices})"
            )
    else:
        errors.append(f"Missing column: '{col}'")
    return errors

def _check_value_ranges(df):
    """
    Check that column values are in expected ranges.
    Returns a list of error messages (empty if all pass).
    """
    errors = []

    assert 'is_wrong_token' in df.columns, "Missing 'is_wrong_token' column"
    is_wrong = df['is_wrong_token'].astype(bool)

    # --- Wrong-token samples must have property == 0 ---
    if is_wrong.any():
        wrong_props = df.loc[is_wrong, 'property'].astype(float)
        n_bad = (wrong_props != 0).sum()
        if n_bad > 0:
            errors.append(
                f"{n_bad} wrong-token samples have property != 0 "
                f"(values: {wrong_props[wrong_props != 0].unique()[:5].tolist()})"
            )

    # --- Similarity values in [0, 1] for ALL rows ---
    sim = df['property'].astype(float)
    if not sim.between(0, 1).all():
        errors.append(
            f"Similarity values out of [0,1]: "
            f"min={sim.min()}, max={sim.max()}"
        )

    # --- Completion ratio in [0, 1] ---
    cr = df['completion_ratio'].astype(float)
    if not cr.between(0, 1).all():
        errors.append(
            f"completion_ratio out of [0,1]: "
            f"min={cr.min()}, max={cr.max()}"
        )

    # --- completion_ratio should be consistent with reactant length / full_length ---
    # (Catches bugs where full_length and completion_ratio get out of sync)
    reactant_lengths = df['reactant'].apply(
        lambda s: len(smi_tokenizer(str(s))[0].split())
    )
    # If your reactants are raw SMILES (not space-separated), use .str.len() instead
    # and adjust the tolerance. This is a rough sanity check, not exact.
    if 'full_length' in df.columns:
        expected_ratio = reactant_lengths / df['full_length'].astype(float)
        drift = (df['completion_ratio'].astype(float) - expected_ratio).abs()
        n_inconsistent = (drift > 0.15).sum()  # generous tolerance
        if n_inconsistent > 0:
            errors.append(
                f"{n_inconsistent} rows where completion_ratio doesn't match "
                f"reactant length / full_length (drift > 15%)"
            )

    # --- Sequence lengths: no empty or suspiciously short ---
    lengths = df['reactant'].str.len()
    n_empty = (lengths == 0).sum()
    if n_empty > 0:
        errors.append(f"{n_empty} empty reactant sequences")

    # --- full_length should be positive ---
    if (df['full_length'] <= 0).any():
        n_bad = (df['full_length'] <= 0).sum()
        errors.append(f"{n_bad} rows with full_length <= 0")

    # --- Product should not be empty ---
    prod_lengths = df['product'].str.len()
    n_empty_prod = (prod_lengths == 0).sum()
    if n_empty_prod > 0:
        errors.append(f"{n_empty_prod} empty product sequences")

    # --- true_most_similar_reactants should not be empty ---
    cond_lengths = df['true_most_similar_reactants'].str.len()
    n_empty_cond = (cond_lengths == 0).sum()
    if n_empty_cond > 0:
        errors.append(f"{n_empty_cond} empty true_most_similar_reactants sequences")

    # --- Real samples: property should not be exactly 0 or 1 too often ---
    # (Catches degenerate tanimoto computation, e.g. comparing identical molecules)
    real_sim = df.loc[~is_wrong, 'property'].astype(float)
    if len(real_sim) > 100:
        frac_exact_1 = (real_sim == 1.0).mean()
        if frac_exact_1 > 0.1:
            errors.append(
                f"{frac_exact_1:.1%} of real samples have tanimoto == 1.0 "
                f"(possible self-comparison bug)"
            )

    return errors

def _print_distributions(df, wrong_token_class=0):
    """Print informational distribution summaries (non-blocking)."""
    is_wrong = df['property'] == wrong_token_class
    n_real = (~is_wrong).sum()
    n_wrong = is_wrong.sum()

    print(f"\n  Total rows: {len(df)}")
    print(f"  Unique products: {df['product'].nunique()}")
    print(f"  Real samples: {n_real} ({100 * n_real / len(df):.1f}%)")
    print(f"  Wrong-token samples: {n_wrong} ({100 * n_wrong / len(df):.1f}%)")

    # Completion ratio distribution
    df = df.copy()  # avoid modifying the original
    df['_completion_bin'] = pd.cut(
        df['completion_ratio'], bins=COMPLETION_BINS,
        labels=COMPLETION_BIN_LABELS, right=False
    )
    print(f"\n  Completion ratio distribution:")
    for label, count in df['_completion_bin'].value_counts().sort_index().items():
        print(f"    {label}: {count} ({100 * count / len(df):.1f}%)")

    # Similarity distribution (real samples only)
    if n_real > 0:
        real_sim = df.loc[~is_wrong, 'property'].astype(float)
        sim_bins = pd.cut(
            real_sim, bins=SIMILARITY_BINS,
            labels=SIMILARITY_BIN_LABELS, right=False
        )
        print(f"\n  Tanimoto similarity distribution (real samples):")
        for label, count in sim_bins.value_counts().sort_index().items():
            print(f"    {label}: {count} ({100 * count / n_real:.1f}%)")
        print(f"\n  Similarity stats: mean={real_sim.mean():.3f}, "
              f"median={real_sim.median():.3f}, std={real_sim.std():.3f}")

    # Short sequences warning
    lengths = df['reactant'].str.len()
    n_short = (lengths <= 3).sum()
    if n_short > 0:
        print(f"\n  WARNING: {n_short} sequences with <= 3 characters")

    # Similarity bin balance warning
    if n_real > 1000:
        real_df = df[~is_wrong].copy()
        real_df['_sim_bin'] = pd.cut(
            real_df['property'].astype(float),
            bins=SIMILARITY_BINS, labels=SIMILARITY_BIN_LABELS, right=False
        )
        bin_counts = real_df['_sim_bin'].value_counts()
        max_count, min_count = bin_counts.max(), bin_counts.min()
        if min_count > 0 and max_count / min_count > 10:
            print(f"  WARNING: similarity bins are highly imbalanced "
                  f"(max/min ratio = {max_count / min_count:.1f})")

def check_partial_sequences_tanimoto(df, wrong_token_class=0):
    """
    Sanity checks for partial sequences with continuous tanimoto similarity labels.

    Runs in three phases:
      1. Column completeness (are all required values present?)
      2. Value ranges (are values in expected bounds?)
      3. Distribution summaries (informational warnings)

    Raises AssertionError on any hard failure in phases 1-2.
    Phase 3 only prints warnings.
    """
    # Phase 1: Column completeness — catch pipeline bugs immediately
    completeness_errors = _check_column_completeness(df, wrong_token_class)
    if completeness_errors:
        error_msg = "Data completeness errors:\n" + "\n".join(
            f"  - {e}" for e in completeness_errors
        )
        raise AssertionError(error_msg)

    # Phase 2: Value ranges
    range_errors = _check_value_ranges(df)
    if range_errors:
        error_msg = "Value range errors:\n" + "\n".join(
            f"  - {e}" for e in range_errors
        )
        raise AssertionError(error_msg)

    # Phase 3: Distribution summaries (informational)
    _print_distributions(df, wrong_token_class)

    # Duplicates check
    n_dupes = df.duplicated(
        subset=['reactant', 'product', 'property', 'true_most_similar_reactants']
    ).sum()
    assert n_dupes == 0, (
        f"{n_dupes} duplicate (reactant, product, property, "
        f"true_most_similar_reactants) triples"
    )

    print("\n  All checks passed.")

# ---------------------------------------------------------------------------
# Deduplication with per-class logging
# ---------------------------------------------------------------------------

def deduplicate_logged(df, class_col="property", wrong_token_class=11,
                       dedup_cols=None):
    """
    Standard global dedup (same as original), but with per-class survival logging
    to diagnose which classes lose the most rows.
    """
    if dedup_cols is None:
        dedup_cols = ["reactant", "product", "true_most_similar_reactants", "property"]

    n_before = len(df)
    pre_counts = df[df[class_col] != wrong_token_class][class_col].value_counts().sort_index()
    pre_wrong = len(df[df[class_col] == wrong_token_class])

    df = df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)

    post_counts = df[df[class_col] != wrong_token_class][class_col].value_counts().sort_index()
    post_wrong = len(df[df[class_col] == wrong_token_class])

    print(f"\n[DEDUP] Global deduplication")
    print(f"  Total: {n_before:,} -> {len(df):,}")
    print(f"  Wrong-token: {pre_wrong:,} -> {post_wrong:,} "
          f"({100*post_wrong/pre_wrong:.1f}% survived)" if pre_wrong > 0 else "")
    print(f"  Per-class survival (real):")
    print(f"  {'Class':>6} {'Before':>10} {'After':>10} {'Survived':>8}")
    for cls in sorted(pre_counts.index):
        before = pre_counts.get(cls, 0)
        after = post_counts.get(cls, 0)
        surv = 100 * after / before if before > 0 else 0
        print(f"  {int(cls):>6} {before:>10,} {after:>10,} {surv:>7.1f}%")
    print()

    return df


def deduplicate_class_balanced(df, class_col="property", wrong_token_class=11,
                                dedup_cols=None):
    """
    Deduplicate within each class independently.

    Why this matters: global dedup removes duplicates by keeping the first
    occurrence. If a partial sequence like "CC(=" appears for class 0 AND
    class 2, global dedup keeps whichever comes first, silently removing it
    from the other class. By deduplicating within each class, both classes
    retain their version.

    For wrong-token samples (class = wrong_token_class), we deduplicate them
    as a single group since they share the catch-all label.
    """
    if dedup_cols is None:
        dedup_cols = ["reactant", "product", "true_most_similar_reactants", "property"]

    n_before = len(df)

    # Split real vs wrong-token
    real_mask = df[class_col] != wrong_token_class
    real_df = df[real_mask]
    wrong_df = df[~real_mask]

    # Log pre-dedup per-class counts
    pre_counts = real_df[class_col].value_counts().sort_index()

    # Deduplicate within each real class independently
    real_deduped = (
        real_df
        .groupby(class_col, group_keys=False)
        .apply(lambda g: g.drop_duplicates(subset=dedup_cols))
    )

    # Deduplicate wrong-token samples globally (they share one label)
    wrong_deduped = wrong_df.drop_duplicates(subset=dedup_cols)

    # Combine
    df_out = pd.concat([real_deduped, wrong_deduped], ignore_index=True)

    # Log post-dedup per-class counts + survival rate
    post_counts = real_deduped[class_col].value_counts().sort_index()

    print(f"\n[DEDUP] Class-balanced deduplication")
    print(f"  Total: {n_before:,} -> {len(df_out):,}")
    print(f"  Wrong-token: {len(wrong_df):,} -> {len(wrong_deduped):,} "
          f"({100*len(wrong_deduped)/len(wrong_df):.1f}% survived)")
    print(f"  Per-class survival (real):")
    print(f"  {'Class':>6} {'Before':>10} {'After':>10} {'Survived':>8}")
    for cls in sorted(pre_counts.index):
        before = pre_counts.get(cls, 0)
        after = post_counts.get(cls, 0)
        surv = 100 * after / before if before > 0 else 0
        print(f"  {int(cls):>6} {before:>10,} {after:>10,} {surv:>7.1f}%")
    print()

    return df_out

# ---------------------------------------------------------------------------
# Class-balanced subsampling
# ---------------------------------------------------------------------------
def subsample_by_completion(df, size_key):
    """Stratified subsampling of partial sequences by completion ratio bins."""
    target_ratios = np.array(ratios)
    df["bin"] = df["completion_ratio"].apply(
        lambda x: target_ratios[np.argmin(np.abs(target_ratios - x))]
    )
    bin_targets = samples_per_bin[size_key]
    subsampled = (
        df.groupby("bin")
        .apply(
            lambda g: g.sample(
                n=min(len(g), bin_targets[g["bin"].iloc[0]]), random_state=42
            )
        )
        .reset_index(drop=True)
    )
    print(f"Subsampled: {len(df)} -> {len(subsampled)}")
    print(f"  Per bin: {subsampled['bin'].value_counts().sort_index().to_dict()}")
    return subsampled


def subsample_by_completion_class_balanced(df, size_key, class_col="property",
                                            completion_col="completion_ratio",
                                            wrong_token_class=11,
                                            wrong_token_fraction=None):
    """
    Subsample with joint stratification by completion ratio AND class.

    Uses the same bin-assignment logic as the original subsample_by_completion
    (nearest-ratio assignment), and the same samples_per_bin / ratios globals.

    Strategy:
    1. Split real vs wrong-token samples
    2. For real samples: allocate equal budget per class, then within each
       class subsample by completion ratio bins
    3. For wrong-token samples: subsample by completion ratio bins only
    4. The wrong_token_fraction controls the ratio (default: 50/50)

    Args:
        df: Full partial sequences dataframe
        size_key: Key into samples_per_bin dict (same as original)
        class_col: Column with reaction type labels
        completion_col: Column with completion ratios
        wrong_token_class: Label for wrong-token augmented samples
        wrong_token_fraction: Fraction of total budget for wrong-token samples.
            None -> 0.5 (1:1 real-to-wrong ratio)
    """
    if wrong_token_fraction is None:
        wrong_token_fraction = 0.5

    # Use the same bin assignment as original
    target_ratios = np.array(ratios)
    df = df.copy()
    df["bin"] = df[completion_col].apply(
        lambda x: target_ratios[np.argmin(np.abs(target_ratios - x))]
    )

    bin_targets_original = samples_per_bin[size_key]
    total_target = sum(bin_targets_original.values())

    real_mask = df[class_col] != wrong_token_class
    real_df = df[real_mask]
    wrong_df = df[~real_mask]

    n_real_target = int(total_target * (1 - wrong_token_fraction))
    n_wrong_target = total_target - n_real_target

    # --- Scale bin targets proportionally for wrong-token samples ---
    original_total = sum(bin_targets_original.values())
    wrong_bin_targets = {
        b: max(1, int(v / original_total * n_wrong_target))
        for b, v in bin_targets_original.items()
    }

    # --- Real samples: equal per class, then by completion bins ---
    real_classes = sorted(real_df[class_col].unique())
    n_per_class = n_real_target // len(real_classes)
    remainder = n_real_target - n_per_class * len(real_classes)

    real_sampled_parts = []
    for i, cls in enumerate(real_classes):
        cls_df = real_df[real_df[class_col] == cls]
        cls_budget = n_per_class + (1 if i < remainder else 0)

        # Scale bin targets proportionally for this class's budget
        cls_bin_targets = {
            b: max(1, int(v / original_total * cls_budget))
            for b, v in bin_targets_original.items()
        }

        cls_sampled = _subsample_by_bins(cls_df, cls_bin_targets)
        real_sampled_parts.append(cls_sampled)

    # --- Wrong-token samples: by completion bins only ---
    wrong_sampled = _subsample_by_bins(wrong_df, wrong_bin_targets)

    result = pd.concat(real_sampled_parts + [wrong_sampled], ignore_index=True)

    # Log result
    print(f"\n[SUBSAMPLE] Class-balanced subsampling: {len(df):,} -> {len(result):,}")
    print(f"  Real: {len(result[result[class_col] != wrong_token_class]):,}  "
          f"Wrong: {len(result[result[class_col] == wrong_token_class]):,}")
    real_result = result[result[class_col] != wrong_token_class]
    counts = real_result[class_col].value_counts().sort_index()
    for cls, count in counts.items():
        print(f"    Class {int(cls):>2}: {count:>8,}")
    print(f"  Per bin: {result['bin'].value_counts().sort_index().to_dict()}")

    return result


def _subsample_by_bins(df, bin_targets):
    """
    Subsample a dataframe using pre-computed per-bin targets.

    Args:
        df: DataFrame with a 'bin' column already assigned
        bin_targets: dict mapping bin_value -> target count
    """
    parts = []
    for bin_val, n_want in bin_targets.items():
        bin_df = df[df["bin"] == bin_val]
        if len(bin_df) >= n_want:
            parts.append(bin_df.sample(n=n_want, random_state=42))
        elif len(bin_df) > 0:
            parts.append(bin_df)  # Take all available

    if not parts:
        return pd.DataFrame(columns=df.columns)
    return pd.concat(parts, ignore_index=True)


def generate_partial_sequences_logged(config, aug_df, vocab):
    """Generate partial sequences with per-class logging at each stage."""
    wrong_token_class = config.classifier_guidance.dataset.wrong_token_class

    # Log input distribution
    log_class_distribution(
        aug_df.rename(columns={"ground_truth_class": "property"}),
        "Input (augmented full sequences)",
        class_col="property",
        wrong_token_class=wrong_token_class,
    )

    # Generate partial sequences (original function)
    partial = generate_partial_sequences_with_wrong_tokens(
        config=config,
        augmented_sequences=aug_df["reactant_predictions"].to_list(),
        augmented_products=aug_df["product_smi"].to_list(),
        values=aug_df["ground_truth_class"].to_list(),
        vocab=vocab,
        start_token="<s>",
        end_token="</s>",
    )

    df = pd.DataFrame(
        partial,
        columns=["reactant", "product", "true_most_similar_reactants",
                 "property", "full_length", "completion_ratio", "is_wrong_token"],
    )

    # Log BEFORE dedup
    log_class_distribution(df, "After partial sequence generation (before dedup)",
                           wrong_token_class=wrong_token_class)
    log_class_seq_length_stats(df, "After partial sequence generation",
                                wrong_token_class=wrong_token_class)

    # Standard global dedup with per-class logging
    df = deduplicate_logged(
        df,
        class_col="property",
        wrong_token_class=wrong_token_class,
    )

    # Log AFTER dedup
    log_class_distribution(df, "After dedup",
                           wrong_token_class=wrong_token_class)

    return df


def generate_partial_sequences_tanimoto_logged(config, aug_df, vocab):
    """Generate partial sequences for tanimoto with logging at each stage."""
    wrong_token_class = config.classifier_guidance.dataset.wrong_token_class

    # Log input distribution
    log_similarity_distribution(
        aug_df.rename(columns={"true_most_similar_reactants_similarity": "property"}),
        "Input (augmented full sequences)",
        wrong_token_class=wrong_token_class,
    )

    # Generate partial sequences (original function)
    partial = generate_partial_sequences_with_wrong_tokens(
        config=config,
        augmented_sequences=aug_df["reactant_predictions"].to_list(),
        augmented_products=aug_df["product_smi"].to_list(),
        augmented_most_similar_reactants=aug_df["true_most_similar_reactants"].to_list(),
        values=aug_df["true_most_similar_reactants_similarity"].to_list(),
        vocab=vocab,
        start_token="<s>",
        end_token="</s>",
    )

    df = pd.DataFrame(
        partial,
        columns=["reactant", "product", "true_most_similar_reactants",
                 "property", "full_length", "completion_ratio", "is_wrong_token"],
    )

    # Log BEFORE dedup
    log_similarity_distribution(df, "After partial sequence generation (before dedup)",
                                 wrong_token_class=wrong_token_class)
    log_similarity_seq_length_stats(df, "After partial sequence generation",
                                     wrong_token_class=wrong_token_class)

    # Standard global dedup with logging
    # For tanimoto, property is a float so per-class logging doesn't apply;
    # we use deduplicate_logged but with similarity-aware reporting
    n_before = len(df)
    df = df.drop_duplicates(
        subset=["reactant", "product", "true_most_similar_reactants", "property"]
    ).reset_index(drop=True)
    print(f"\n[DEDUP] Partial sequences: {n_before:,} -> {len(df):,} after dedup")

    # Log AFTER dedup
    log_similarity_distribution(df, "After dedup",
                                 wrong_token_class=wrong_token_class)

    return df

