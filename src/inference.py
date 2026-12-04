import os
import pickle
from os.path import join

from data import load_test_data
from training import *
from regression import closest_to_mean
from checkpoints import resolve_checkpoint_ids, load_checked
import argparse
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Trains a neural regressor.")

    # 1. saved-dir (optional)
    parser.add_argument(
        "--saved",
        type=str,
        default="./neuralregressor",
        help="Directory containing the saved models (default: ./neuralregressor)."
    )

    # 2. input csv file (required)
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the csv containing the input data."
    )

    # 2. output-dir (required)
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Directory where to dump the inferences."
    )

    return parser.parse_args()


def save_prediction(idx: np.ndarray, pred: np.ndarray, path: str):
    """
    Save predictions as a CSV file with columns var1, var2, ...

    Parameters:
        idx: (np.ndarray): Array of indexes (curves' names)
        pred (np.ndarray): Array of predictions with shape (n_instances, n_dimensions).
        path (str): Path to the CSV file where results will be saved.
    """
    # Create column names: var1, var2, ...
    n_features = pred.shape[1]
    col_names = [f"var{i+1}" for i in range(n_features)]

    # Build DataFrame
    df = pd.DataFrame(pred, columns=col_names, index=idx)

    # Ensure the directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Save to CSV
    df.to_csv(path, index=True, index_label='Sample')


if __name__ == '__main__':
    args = parse_args()

    model_path = args.saved
    out_dir = args.out

    idx, Gin, tot_vol = load_test_data(path=args.input, normalize=True, return_index=True, return_normalization_col=True)

    model_params = pickle.load(open(join(model_path, 'params.dict'), 'rb'))
    Gi_dim = model_params['Gi_dim']
    V_dim = model_params['V_dim']
    Go_dim = model_params['Go_dim']
    assert Gin.shape[1] == Gi_dim, \
        (f'Unexpected dimension for input gas. Expected by the model: {Gi_dim}, '
         f'found in {args.input}: {Gin.shape[1]}')

    ids = resolve_checkpoint_ids(model_path)  # fails early, listing missing files, if the package is incomplete

    print('Loading AE-type 1 over (z,y)')
    regressor_a_pca = load_checked(NewRegressorA_pca(), model_path, ids['A_pca'])

    print('Loading AE-type 1 over (Z,Y)')
    regressor_a_raw = load_checked(NewRegressorA_raw(Gi_dim, V_dim, Go_dim), model_path, ids['A_raw'])

    print('Loading AE-type 2 over (z,y)')
    regressor_b_pca = load_checked(NewRegressorB_pca(), model_path, ids['B_pca'])

    print('Loading AE-type 2 over (Z,Y)')
    regressor_b_raw = load_checked(NewRegressorB_raw(Gi_dim, V_dim, Go_dim), model_path, ids['B_raw'])

    uncertainty_X = joblib.load(join(model_path, 'uncertainty_X.pkl'))

    print("[Done]")

    Y1, _, Z1 = regressor_a_pca.predict(Gin, return_XZ=True)
    Y2, _, Z2 = regressor_a_raw.predict(Gin, return_XZ=True)
    Y3, _, Z3 = regressor_b_pca.predict(Gin, return_XZ=True)
    Y4, _, Z4 = regressor_b_raw.predict(Gin, return_XZ=True)


    # out-gas is taken as an ensemble of 4 models, and returns the "closest to mean" curve
    Ypred = np.asarray([closest_to_mean(curves=list(preds)) for preds in zip(Y1, Y2, Y3, Y4)])
    Ypred *= tot_vol

    # out-vol is taken from RegressorB_pca
    Zpred = Z3*tot_vol
    Zpred = np.clip(Zpred, a_min=0, a_max=tot_vol)
    Zpred = np.diff(Zpred, axis=1, prepend=0)
    Zpred = np.clip(Zpred, a_min=0, a_max=None)

    # saving predictions to file
    path_Gout = join(out_dir, 'Gout.csv')
    path_Vout = join(out_dir, 'Vout.csv')

    print(f"Saving predicted gas-out to {path_Gout}")
    save_prediction(idx, Ypred, path_Gout)

    print(f"Saving predicted gas-out to {path_Vout}")
    save_prediction(idx, Zpred, path_Vout)

    ood_examples = uncertainty_X.predict(Gin)
    if ood_examples.any():
        print(f'High uncertainty (>.95%) reached for models:')
        for ood in idx[ood_examples]:
            print(f'\t{ood}')
    else:
        print(f'No out-of-distribution test input found')

    print("[Done]")


