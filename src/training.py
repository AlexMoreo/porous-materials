import os
import pickle

import joblib

from data import load_both_data
from nn_modules import RegressorA, RegressorB
from regression import NeuralRegressor
import argparse

from uncertainty import Uncertainty
from checkpoints import IDS


def parse_args():
    parser = argparse.ArgumentParser(description="Trains a neural regressor.")

    # 1. gas-input (required)
    parser.add_argument(
        "--gas-input",
        type=str,
        required=True,
        help="Path to the gas input csv file"
    )

    # 2. gas-output (required)
    parser.add_argument(
        "--gas-output",
        type=str,
        required=True,
        help="Path to the gas output csv file"
    )

    # 3. save-dir (optional)
    parser.add_argument(
        "--save",
        type=str,
        default="./neuralregressor",
        help="Directory where to store the learned models (default: ./neuralregressor)."
    )

    # 4. excluded models (optional)
    parser.add_argument(
        "--exclude-models",
        nargs="+",  # list of string model names
        default=[],
        help="List of models to exclude (default: none)."
    )

    # 5. device (opcional)
    parser.add_argument(
        "--cpu",
        action='store_true',
        help="Activate cpu-only mode (default: cuda)"
    )

    return parser.parse_args()


def NewRegressorA_pca(model_path=None, cuda=False):
    return NeuralRegressor(
        model=RegressorA(
            Xdim=10, Zdim=10, Ydim=10, Ldim=1024, hidden=[1024]
        ), wX=0, wZ=0.0001, X_red=10, Z_red=10, Y_red=10, lr=0.001, cuda=cuda,
        weight_decay=0.00000001, max_epochs=25_000, normalize_XYZ=True,
        checkpoint_dir=model_path, checkpoint_id=IDS['A_pca'],
        allow_incomplete_Y=False, allow_incomplete_Z=False
    )


def NewRegressorA_raw(Gi_dim, V_dim, Go_dim, model_path=None, cuda=False):
    return NeuralRegressor(
        model=RegressorA(
            Xdim=Gi_dim, Zdim=V_dim, Ydim=Go_dim, Ldim=1024, hidden=[1024]
        ), wX=0, wZ=0.0001,
        #X_red=Gi_dim, Z_red=V_dim, Y_red=Go_dim,
        lr=0.001, cuda=cuda,
        weight_decay=0.00000001, max_epochs=50_000, normalize_XYZ=True,
        checkpoint_dir=model_path, checkpoint_id=IDS['A_raw'],
        allow_incomplete_Y=True, allow_incomplete_Z=True
    )


def NewRegressorB_pca(model_path=None, cuda=False):
    return NeuralRegressor(
        model=RegressorB(
            Xdim=10, Zdim=10, Ydim=10, Ldim=1024, hidden=[1024]
        ), wX=0, wZ=0.001, X_red=10, Z_red=10, Y_red=10, lr=0.001, cuda=cuda,
        weight_decay=0.00000001, max_epochs=25_000, normalize_XYZ=True,
        checkpoint_dir=model_path, checkpoint_id=IDS['B_pca'],
        allow_incomplete_Y=False, allow_incomplete_Z = False
    )


def NewRegressorB_raw(Gi_dim, V_dim, Go_dim, model_path=None, cuda=False):
    return NeuralRegressor(
        model=RegressorB(
            Xdim=Gi_dim, Zdim=V_dim, Ydim=Go_dim, Ldim=1024, hidden=[1024]
        ), wX=0, wZ=0.001,
        # X_red=Gi_dim, Z_red=V_dim, Y_red=Go_dim,
        lr=0.001, cuda=cuda,
        weight_decay=0.00000001, max_epochs=50_000, normalize_XYZ=True,
        checkpoint_dir=model_path, checkpoint_id=IDS['B_raw'],
        allow_incomplete_Y=True, allow_incomplete_Z=True
    )


if __name__ == '__main__':

    args = parse_args()

    model_path = args.save
    path_h2 = args.gas_output
    path_n2 = args.gas_input

    cuda = not args.cpu
    print(f'Input gas: {path_n2}')
    print(f'Output gas: {path_h2}')
    print(f'Save directoty: {model_path}')
    print(f'Exclude models: {args.exclude_models}')
    print(f'Cuda {cuda}')

    test_names, Vin, Gin, Gout = load_both_data(
        path_input_gas=path_n2, path_output_gas=path_h2, cumulate_vol=True, normalize=True,
        return_index=True, exclude_id=args.exclude_models
    )
    print(f'final selection has {len(test_names)} models')

    os.makedirs(model_path, exist_ok=True)

    Gi_dim = Gin.shape[1]
    V_dim = Vin.shape[1]
    Go_dim = Gout.shape[1]

    model_params = {
        'Gi_dim': Gi_dim,
        'V_dim': V_dim,
        'Go_dim': Go_dim
    }
    pickle.dump(model_params, open(os.path.join(model_path, 'params.dict'), 'wb'), pickle.HIGHEST_PROTOCOL)

    print('Training RegressorA_pca')
    regressor_a_pca = NewRegressorA_pca(model_path, cuda=cuda).fit(Gin, Gout, Vin)

    print('Training RegressorA_raw')
    regressor_a_raw = NewRegressorA_raw(Gi_dim, V_dim, Go_dim, model_path, cuda=cuda).fit(Gin, Gout, Vin)

    print('Training RegressorB_pca')
    regressor_b_pca = NewRegressorB_pca(model_path, cuda=cuda).fit(Gin, Gout, Vin)

    print('Training RegressorB_raw')
    regressor_b_raw = NewRegressorB_raw(Gi_dim, V_dim, Go_dim, model_path, cuda=cuda).fit(Gin, Gout, Vin)

    uncertainty_X = Uncertainty().fit(Gin)
    joblib.dump(uncertainty_X, os.path.join(model_path, 'uncertainty_X.pkl'))

    print("[Done]")
