"""
Naming of the files that make up a trained package (the directory passed as --save / --saved).

The four regressors used to be identified as AEzy / AEZY / AE2zy / AE2ZY, i.e., names that differ
only in letter case. On case-insensitive file systems (default on Windows and macOS) 'best_model_AEzy.pt'
and 'best_model_AEZY.pt' are the *same* file, so copying/zipping/unzipping a package there silently
overwrites half of it. The ids below differ by more than case. Packages that use the legacy ids
are still readable (see `resolve_checkpoint_ids`).
"""
import os

# key -> id used for new packages: 'comp' = compressed (PCA-reduced, 10-dim) spaces; 'full' = raw spaces
IDS = {
    'A_pca': 'AEcomp',
    'A_raw': 'AEfull',
    'B_pca': 'AE2comp',
    'B_raw': 'AE2full',
}

# ids of packages created before the renaming (kept for backward compatibility)
LEGACY_IDS = {
    'A_pca': 'AEzy',
    'A_raw': 'AEZY',
    'B_pca': 'AE2zy',
    'B_raw': 'AE2ZY',
}

CASE_HINT = (
    'If this package was copied, zipped or unzipped on Windows or macOS, files whose names differ only '
    'in letter case (e.g., AEzy / AEZY) overwrite each other and part of the package is lost; in that '
    'case, get a fresh copy of the original package (or re-train it). Packages trained with the current '
    'code use the ids AEcomp / AEfull / AE2comp / AE2full and are not affected.'
)


def required_files(checkpoint_id):
    return [f'best_model_{checkpoint_id}.pt'] + [f'{checkpoint_id}_adapt{v}.pkl' for v in 'XYZ']


def resolve_checkpoint_ids(model_dir):
    """
    Returns {key: checkpoint_id} for the four regressors of the package stored in `model_dir`,
    using the current ids when available and the legacy ids otherwise. Raises an informative error
    listing the missing files if the package is incomplete.
    """
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f'model directory not found: {model_dir}')
    present = set(os.listdir(model_dir))  # exact (case-preserving) names
    if 'params.dict' not in present:
        raise FileNotFoundError(f'params.dict not found in {model_dir}')

    resolved, missing_report = {}, []
    for key, new_id in IDS.items():
        candidates = [new_id, LEGACY_IDS[key]]
        for cid in candidates:
            if all(f in present for f in required_files(cid)):
                resolved[key] = cid
                break
        else:
            # report against the candidate that is closest to being complete
            best = min(candidates, key=lambda c: sum(f not in present for f in required_files(c)))
            missing_report.append((key, best, [f for f in required_files(best) if f not in present]))

    if missing_report:
        lines = [f'  - regressor {IDS[key]} (legacy name {LEGACY_IDS[key]}): missing {", ".join(files)} '
                 f'(looked for ids "{cid}")' for key, cid, files in missing_report]
        raise FileNotFoundError(
            f'The model package in {model_dir} is incomplete:\n' + '\n'.join(lines) + '\n' + CASE_HINT
        )
    return resolved


def load_checked(regressor, model_dir, checkpoint_id):
    """Loads best_model_{checkpoint_id}.pt, turning a shape mismatch into an explicit diagnosis."""
    path = os.path.join(model_dir, f'best_model_{checkpoint_id}.pt')
    try:
        return regressor.load_model(path)
    except RuntimeError as e:
        if 'size mismatch' not in str(e):
            raise
        raise RuntimeError(
            f'The weights in {path} do not fit the architecture expected for "{checkpoint_id}" given the '
            f'dimensions in params.dict. The package is inconsistent (or damaged).\n{CASE_HINT}\n'
            f'Original error:\n{e}'
        ) from e
