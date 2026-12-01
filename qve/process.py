# VERSION NOTE
# Clean since v1-clean-2026-11-01. Results produced with commits before this tag
# (tag v0-april-2026-submitted) used trace-normalised train and raw test kernels and
# unseeded PCA and are not comparable. See README.md and BRANCHES.md.
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
import numpy as np
import warnings


def _resolve_fix_leakage(fix_leakage, name):
    """fix_leakage=None (argument left out) keeps the behaviour of every run so far, the MinMaxScaler
    fitted on train + test rows together, and says so in a warning.  An explicit False or True is silent."""
    if fix_leakage is None:
        warnings.warn(
            "%s: fix_leakage was not given, so the MinMaxScaler is fitted on the train and test rows "
            "together (transductive scaling, as in every run up to Nov 2026 and in the main comparison of "
            "the paper). Pass fix_leakage=False to keep this without the warning, or fix_leakage=True to "
            "fit the scaler on the training rows only." % name, UserWarning, stacklevel=3)
        return False
    return bool(fix_leakage)


# EDITED: pre-computed data
def data_prepare_cv(n_dim, sample_train, sample_test, fix_leakage=None, pi_angles=False,
                    svd_solver="full", random_state=0):
    """
    StandardScaler and PCA fitted on train, then MinMaxScaler to [-1, 1] (or [-pi, pi]).

    fix_leakage: False fits the MinMaxScaler on train + test rows together (the reported pipelines
        pass this explicitly), True fits it on the training rows only.  Left out (None) it behaves as
        False and warns (14 Nov 2026); no default behaviour changed.
    svd_solver, random_state: the PCA solver, explicit arguments since 14 Nov 2026 with the values
        used since 1 Nov 2026 as defaults ("full", 0).  The April 2026 runs used
        svd_solver="auto", random_state=None.
    """
    fix_leakage = _resolve_fix_leakage(fix_leakage, "data_prepare_cv")
    std_scale = StandardScaler().fit(sample_train)
    sample_train = std_scale.transform(sample_train)
    sample_test = std_scale.transform(sample_test)
    # Nov 2026: svd_solver="full" + random_state=0 for a deterministic PCA.  Until then
    # svd_solver="auto" picked the randomized solver with no seed, so repeated runs differed
    # at about 1e-5 in the angles; the April 2026 runs are reproduced only to that level.
    # Cost: ~0.55 s on a 2,000 x 1,152 array (vs 0.04 s randomized), negligible next to the kernel.
    pca = PCA(n_components=n_dim, svd_solver=svd_solver, random_state=random_state).fit(sample_train)
    sample_train = pca.transform(sample_train)
    sample_test = pca.transform(sample_test)
    angle_range = np.pi if pi_angles else 1
    if fix_leakage:
        minmax_scale = MinMaxScaler(feature_range=(-angle_range, angle_range)).fit(sample_train)
    else:
        samples = np.append(sample_train, sample_test, axis=0)
        minmax_scale = MinMaxScaler(feature_range=(-angle_range, angle_range)).fit(samples)
    sample_train = minmax_scale.transform(sample_train)
    sample_test = minmax_scale.transform(sample_test)
    return sample_train, sample_test

def data_prepare(n_dim, sample_train, sample_test, nb1, nb2, fix_leakage=None, pi_angles=False,
                 svd_solver=None, random_state=None):
    """
    Scales data, applies PCA, and then re-scales using MinMaxScaler.
    nb1 and nb2 control the number of samples returned.
    fix_leakage: if True, fit MinMaxScaler on train only; False fits it on train + test rows together.
        Left out (None) it behaves as False and warns (14 Nov 2026).
    pi_angles: if True, scale to [-pi, pi] instead of [-1, 1] (default False preserves legacy behavior).
    svd_solver, random_state: the PCA solver.  Left out (None), svd_solver is "auto" with no seed, the
        April 2026 behaviour (sklearn may pick the randomized solver, so repeated calls can differ at
        about 1e-5), and a warning says so.  Pass svd_solver="full", random_state=0 for the
        deterministic PCA of data_prepare_cv.  No reported result calls this function.
    """
    fix_leakage = _resolve_fix_leakage(fix_leakage, "data_prepare")
    if svd_solver is None:
        warnings.warn(
            "data_prepare: svd_solver was not given, so PCA runs with svd_solver='auto' and "
            "random_state=%r (the April 2026 behaviour; repeated calls can differ at about 1e-5). Pass "
            "svd_solver='full', random_state=0 for the deterministic PCA of data_prepare_cv."
            % (random_state,), UserWarning, stacklevel=2)
        svd_solver = "auto"
    std_scale = StandardScaler().fit(sample_train)
    sample_train = std_scale.transform(sample_train)
    sample_test = std_scale.transform(sample_test)
    pca = PCA(n_components=n_dim, svd_solver=svd_solver, random_state=random_state).fit(sample_train)
    sample_train = pca.transform(sample_train)
    sample_test = pca.transform(sample_test)
    angle_range = np.pi if pi_angles else 1
    if fix_leakage:
        minmax_scale = MinMaxScaler(feature_range=(-angle_range, angle_range)).fit(sample_train)
    else:
        # Fit MinMaxScaler on the combined data
        samples = np.append(sample_train, sample_test, axis=0)
        minmax_scale = MinMaxScaler(feature_range=(-angle_range, angle_range)).fit(samples)
    sample_train = minmax_scale.transform(sample_train)[:nb1]
    sample_test = minmax_scale.transform(sample_test)[:nb2]
    return sample_train, sample_test

def process_folds(n_folds, input_csv, output_csv):
    # Load the CSV file
    df = pd.read_csv(input_csv)

    # Filter by number of folds
    filtered_df = df[df['Fold'] <= n_folds]

    # Group by 'n_dim' and calculate mean and std
    mean_metrics = filtered_df.groupby('n_dim').mean(numeric_only=True)
    std_metrics = filtered_df.groupby('n_dim').std(numeric_only=True)

    # Create mean/std results DataFrame
    mean_results = pd.DataFrame({
        'n_dim': mean_metrics.index,
        'Mean_Train_Acc': mean_metrics['Train Acc (%)'].values,
        'Std_Train_Acc': std_metrics['Train Acc (%)'].values,
        'Mean_Test_Acc': mean_metrics['Test Acc (%)'].values,
        'Std_Test_Acc': std_metrics['Test Acc (%)'].values,
        'Mean_Precision': mean_metrics['Precision'].values,
        'Std_Precision': std_metrics['Precision'].values,
        'Mean_F1': mean_metrics['F1'].values,
        'Std_F1': std_metrics['F1'].values,
        'Mean_AUC': mean_metrics['AUC'].values,
        'Std_AUC': std_metrics['AUC'].values,
        'Mean_Total_Time': mean_metrics['Total Time (s)'].values,
        'Std_Total_Time': std_metrics['Total Time (s)'].values,
        'Mean_Peak_Memory_Usage': mean_metrics['Avg Memory Usage (MB)'].values,
        'Std_Peak_Memory_Usage': std_metrics['Avg Memory Usage (MB)'].values,
    })

    # Save regular results
    mean_results.to_csv(output_csv, index=False)

    # Build formatted version
    formatted_summary = pd.DataFrame()
    for idx, row in mean_results.iterrows():
        formatted_row = {}
        for key in mean_results.columns:
            if key.startswith("Mean_"):
                metric_name = key.replace("Mean_", "")
                std_key = "Std_" + metric_name
                mean_val = row[key]
                std_val = row[std_key]
                formatted_row[metric_name] = f"{mean_val:.3f} ± {std_val:.3f}"
        formatted_summary = pd.concat([formatted_summary, pd.DataFrame([formatted_row])], ignore_index=True)

    # Save the formatted version
    formatted_output_csv = os.path.splitext(output_csv)[0] + "_formatted.csv"
    formatted_summary.to_csv(formatted_output_csv, index=False)
    print(f"Cross-validation results".center(60,"-"))
    print(mean_results)
    print(f"Mean+std:")
    print(formatted_summary)
    return mean_results