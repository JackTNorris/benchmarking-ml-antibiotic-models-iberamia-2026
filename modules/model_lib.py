# TODO: clean up imports
# TODO: clean up default args, some redundancies already present
# TODO: write some unit tests
# TODO: add a linter and prettier
# TODO: add in some parallelization where possible

from functools import lru_cache
import torch
from torch import nn
import xgboost as xgb
from model_lib_types import AnnConfig, XGBClassificationConfig, ChempropConfig, RandomForestClassificationConfig, LogisticRegressionConfig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier
from typing import  Optional, Any, Union, List, Tuple, Dict
from lightning import pytorch as pl
import chemprop
from dataclasses import dataclass
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedShuffleSplit,
)
from smiles_encoder import SMILESEncoder
import optuna
import json

XY = Tuple[Any, Any]

# Framework-agnostic payload for xgboost and torch models
@dataclass
class EvalResult:
    metrics: Dict[str, Any]
    y_pred: Optional[np.ndarray] = None
    y_true: Optional[np.ndarray] = None
    extra: Dict[str, Any] = None

class GaleanoLabModelUtility:
    # =========================== #
    # CONSTRUCTOR DEFAULT CONFIG  #
    # =========================== #
    def __init__(self) -> None:
        self.default_config_ann: AnnConfig = {
            "input_dim": 2048,
            "output_dim": 1,
            "hidden_layers": [],
            "activation": "relu",
        }

        self.default_config_xgb_classification: XGBClassificationConfig = {
            "objective": "binary:logistic",
            "colsample_bytree": 0.3,
            "learning_rate": 0.1,
            "max_depth": 6,
            "alpha": 10,
            "n_estimators": 500,
            "early_stopping_rounds": 50,
            "eval_metric": "auc",
            "device": "cpu",
            "scale_pos_weight": 1.0,
        }

        self.default_config_chemprop_model: ChempropConfig = {
            "depth": 5,
            "message_hidden_dim": 1600,
            "ffn_hidden_dim": None,
            "ffn_num_layers": 0,
            "dropout": 0.35,
            "lr": 0.05
        }

        self.default_config_random_forest: RandomForestClassificationConfig = {
            "n_estimators": 100,
            "max_depth": 6,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "random_state": 42,
        }
        self.default_config_logistic_regression: LogisticRegressionConfig = {
            "penalty": 'l2',
            "dual": False,
            "tol": 1e-4,
            "C": 1.0,
            "fit_intercept": True,
            "intercept_scaling": 1,
            "class_weight": None,
            "random_state": 42,
            "solver": 'lbfgs',
            "max_iter": 100,
            "multi_class": 'auto',
            "verbose": 0,
            "warm_start": False,
            "n_jobs": None
        }

    # ========================= #
    # MODEL CREATORS            #
    # ========================= #

    # -------------------------
    # Create XGBoost Classification Model:
    # -------------------------
    def create_xg_boost_classification_model(
        self,
        params: Optional[XGBClassificationConfig] = None,
    ) -> xgb.XGBClassifier:
        params = params or self.default_config_xgb_classification
        model: xgb.XGBClassifier = xgb.XGBClassifier(**params)
        return model

    # -------------------------
    # Create random forest classification Model:
    # -------------------------
    def create_random_forest_classification_model(
        self,
        params: Optional[RandomForestClassificationConfig] = None,
    ) -> RandomForestClassifier:
        params = params or self.default_config_random_forest
        model: RandomForestClassifier = RandomForestClassifier(**params)
        return model

    # -------------------------
    # Create logistic regression classification model:
    # -------------------------
    def create_logistic_regression_classification_model(
        self,
        params: Optional[LogisticRegressionConfig] = None,
    ) -> LogisticRegression:
        params = params or self.default_config_logistic_regression
        model: LogisticRegression = LogisticRegression(**params)
        return model

    # -------------------------
    # Create ANN:
    # -------------------------
    def create_classification_ann_model(
        self,
        params: Optional[AnnConfig] = None,
    ) -> pl.LightningModule:
        params = params or self.default_config_ann
        return self._ClassificationLightningWrapper(
            input_dim=params["input_dim"],
            hidden_layers=params["hidden_layers"],
            output_dim=params["output_dim"],
            activation=params["activation"],
            lr=float(params.get("learning_rate", 1e-3)),
        )

    # -------------------------
    # Create Chemprop Model:
    # takes in ChempropConfig parameters and global features length (what is appended to the GNN-output)
    # -------------------------
    # TODO: add better customization for "global features length"
    def create_chemprop_model(
        self,
        params: Optional[ChempropConfig] = None,
        global_features_length: int = 0,
    ) -> chemprop.models.MPNN:
        params = params or self.default_config_chemprop_model
        mp = chemprop.nn.BondMessagePassing(
            d_h=params['message_hidden_dim'],
            depth=params['depth'],
            dropout=params['dropout']
        )
        agg = chemprop.nn.MeanAggregation()
        ffn = chemprop.nn.BinaryClassificationFFN(
            input_dim=params['message_hidden_dim'] + global_features_length,
            hidden_dim=params['ffn_hidden_dim'],
            n_layers=params['ffn_num_layers'],
            dropout=params['dropout']
        )
        batch_norm = False
        metric_list = [chemprop.nn.metrics.BinaryAUROC(), chemprop.nn.metrics.BinaryAUPRC()]
        model = chemprop.models.MPNN(mp, agg, ffn, batch_norm, metric_list)
        return model



    # ========================= #
    # TRAINING                  #
    # ========================= #
    # TODO: create DataLoader class so I don't need to load everything in memory
    # TODO: add in SChemNet
    # TODO: add train_ensemble?
    def train_model(
        self,
        model: Union[nn.Module, xgb.XGBModel, LogisticRegression, RandomForestClassifier],
        train_data: Union[List, XY],
        val_data: Optional[Union[List, XY]],
        checkpointing: Optional[pl.callbacks.ModelCheckpoint] = None,
        max_epochs: int = 30,
        xgb_verbose: Union[bool, int] = False,
    ) -> None:
        if isinstance(model, nn.Module):
            self._train_torch(
                model=model,
                train_data=train_data,   
                val_data=val_data,       
                checkpointing=checkpointing,
                max_epochs=max_epochs,
            )
        elif isinstance(model, xgb.XGBModel):
            self._train_xgb(
                model=model,
                train_data=train_data,   
                val_data=val_data,       
                verbose=xgb_verbose,
            )
        elif isinstance(model, LogisticRegression):
            self._train_logistic_regression(
                model=model,
                train_data=train_data,   
                val_data=val_data,       
            )
        elif isinstance(model, RandomForestClassifier):
            self._train_random_forest(
                model=model,
                train_data=train_data,   
                val_data=val_data,       
            )
        else:
            raise TypeError("Model must be either a torch.nn.Module, xgboost.XGBModel, sklearn LogisticRegression, or sklearn RandomForestClassifier.")

    # -------------------------
    # XGBoost Training Logic
    # -------------------------
    def _train_xgb(
        self,
        model: xgb.XGBModel,
        train_data: XY,
        val_data: Optional[XY],
        *,
        verbose: Union[bool, int],
    ) -> None:
        X_train, y_train = self._unpack_xy(train_data, name="train_data")

        fit_kwargs = {}
        if val_data is not None:
            X_val, y_val = self._unpack_xy(val_data, name="val_data")
            fit_kwargs["eval_set"] = [(X_val, y_val)]

        # XGBModel.fit expects (X, y, ...)
        model.fit(X_train, y_train, verbose=verbose, **fit_kwargs)

    def _train_random_forest(
        self,
        model: RandomForestClassifier,
        train_data: XY,
        val_data: Optional[XY],
    ) -> None:
        X_train, y_train = self._unpack_xy(train_data, name="train_data")

        # sklearn RandomForest doesn't use validation during fit
        model.fit(X_train, y_train)


    def _train_logistic_regression(
        self,
        model: LogisticRegression,
        train_data: XY,
        val_data: Optional[XY],
    ) -> None:
        X_train, y_train = self._unpack_xy(train_data, name="train_data")
        # sklearn LogisticRegression also ignores validation during fit
        model.fit(X_train, y_train)

    # -------------------------
    # Torch Training Logic
    # -------------------------
    # TODO: shuffling between epochs, early stopping?
    def _train_torch(
        self,
        model: nn.Module,
        train_data: List,
        val_data: Optional[List],
        *,
        checkpointing: Optional[pl.callbacks.ModelCheckpoint],
        max_epochs: int,
    ) -> None:
        if isinstance(model, chemprop.models.MPNN):
            train_loader = chemprop.data.build_dataloader(
                chemprop.data.MoleculeDataset(train_data),
                num_workers=0,
                shuffle=True,
            )
            val_loader = None if val_data is None else chemprop.data.build_dataloader(
                chemprop.data.MoleculeDataset(val_data),
                num_workers=0,
                shuffle=False,
            )
        else:
            # batch size using same default as chemprop
            train_loader = torch.utils.data.DataLoader(
                train_data, batch_size=64, shuffle=True, num_workers=0
            )
            val_loader = None if val_data is None else torch.utils.data.DataLoader(
                val_data, batch_size=64, shuffle=False, num_workers=0
            )
        
        trainer = pl.Trainer(
            logger=True,
            enable_checkpointing=True,
            enable_progress_bar=True,
            accelerator="auto",
            devices=1,
            max_epochs=max_epochs,
            callbacks=[checkpointing] if checkpointing else [],
            log_every_n_steps=1,
        )
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)


    # ========================= #
    # EVALUATION                #
    # ========================= #
    def evaluate_model(
        self,
        model: Union[nn.Module, xgb.XGBModel, LogisticRegression, RandomForestClassifier],
        test_data: Any,
        *,
        # optional knobs
        accelerator: str = "auto",
        devices: Union[int, str] = 1,
        enable_progress_bar: bool = True,
        return_predictions: bool = True,
        xgb_predict_kwargs: Optional[Dict[str, Any]] = None,
    ) -> EvalResult:
        # ____________
        # PyTorch path
        # ____________
        if isinstance(model, nn.Module):
            # If the user already passed a DataLoader, use it directly.
            if isinstance(test_data, torch.utils.data.DataLoader):
                test_loader = test_data
            else:
                # Chemprop MPNN expects MoleculeDataset + chemprop build_dataloader
                if isinstance(model, chemprop.models.MPNN):
                    dataset = chemprop.data.MoleculeDataset(test_data)
                    test_loader = chemprop.data.build_dataloader(
                        dataset,
                        num_workers=0,     # chemprop often prefers 0 unless you know it’s safe
                        shuffle=False,
                    )
                else:
                    test_loader = torch.utils.data.DataLoader(
                        test_data,
                        batch_size=64,
                        shuffle=False,
                        num_workers=0,
                        # pin_memory=True,
                    )
    
            trainer = pl.Trainer(
                logger=None,
                enable_checkpointing=False,
                enable_progress_bar=enable_progress_bar,
                accelerator=accelerator,
                devices=devices,
                callbacks=[],
            )

            # Lightning returns a list of dicts (one per dataloader) from `test_step`.
            with torch.inference_mode():
                test_outputs = trainer.test(model, dataloaders=test_loader)
                y_pred, y_true = self._get_predicted_actual_pair(model, test_data)
    
            # Best-effort: normalize metrics dict
            metrics: Dict[str, Any] = {}
            if isinstance(test_outputs, list) and len(test_outputs) > 0 and isinstance(test_outputs[0], dict):
                metrics = dict(test_outputs[0])

            return EvalResult(metrics=metrics, y_pred=y_pred, y_true=y_true, extra={"test_outputs": test_outputs})
        
        elif isinstance(model, xgb.XGBModel):
            xgb_predict_kwargs = xgb_predict_kwargs or {}
            metrics = {}

            # very data sent as tuple
            assert isinstance(test_data, (tuple, list)) and len(test_data) == 2, "data must be sent as tuple for xgb"
            X, y = test_data

            # output_margin=True for raw scores before logistic transformation
            y_pred = np.asarray(model.predict(X, **xgb_predict_kwargs))
            y_true = np.asarray(y)
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_pred))
            metrics["average_precision"] = float(average_precision_score(y_true, y_pred))

            return EvalResult(metrics=metrics, y_pred=y_pred if return_predictions else None, y_true=y_true, extra={})
        
        elif isinstance(model, LogisticRegression):
            assert isinstance(test_data, (tuple, list)) and len(test_data) == 2, "data must be sent as tuple for LogisticRegression"
            X, y = test_data
            y_pred_proba = model.predict_proba(X)[:, 1]  # Get probability of positive class
            y_true = np.asarray(y)
            metrics = {
                "roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
                "average_precision": float(average_precision_score(y_true, y_pred_proba))
            }
            return EvalResult(metrics=metrics, y_pred=y_pred_proba if return_predictions else None, y_true=y_true, extra={})

        elif isinstance(model, RandomForestClassifier):
            assert isinstance(test_data, (tuple, list)) and len(test_data) == 2, "data must be sent as tuple for RandomForestClassifier"
            X, y = test_data
            y_pred_proba = model.predict_proba(X)[:, 1]  # Get probability of positive class
            y_true = np.asarray(y)  
            metrics = {
                "roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
                "average_precision": float(average_precision_score(y_true, y_pred_proba))
            }
            return EvalResult(metrics=metrics, y_pred=y_pred_proba if return_predictions else None, y_true=y_true, extra={})
        else:
            raise TypeError("Model must be either a torch.nn.Module, xgboost.XGBModel, or sklearn LogisticRegression.")
    # ========================= #
    # OPTIMIZATION              #
    # ========================= #
    # TODO: fix typing
    # TODO: fine tooth combing through functionality of random forest and logistic regression shit
    def optimize_model(
            self,
            model_type: str, # "ann", "xgb", or "chemprop"
            train_data: List | Tuple,
            val_data: List | Tuple,
            n_trials: int = 30,
            timeout: Optional[int] = None,
            checkpoint_root_dir="optuna_checkpoints",
            global_features_length = 0,
            ann_input_dimension = 2048
        ) -> optuna.Study:
            
            trial_history = []
            results_file = f"{checkpoint_root_dir}_results.json"
            def save_callback(study, trial):
                # Extract trial info
                trial_data = {
                    "number": trial.number,
                    "score": trial.value,
                    "params": trial.params,
                    "state": str(trial.state),
                    "duration": str(trial.duration)
                }
                trial_history.append(trial_data)
                
                # Write to JSON file
                with open(results_file, "w") as f:
                    json.dump(trial_history, f, indent=4)
            
            def objective(trial: optuna.Trial):
                # --- BASIC ANN MODEL --- #
                checkpoint_dir = f"{checkpoint_root_dir}/{trial.number}"
                os.makedirs(checkpoint_dir, exist_ok=True)

                if model_type == "ann":
                    # 1. Suggest the depth (number of layers)
                    n_layers = trial.suggest_int("n_layers", 1, 3)

                    hidden_layers = []
                    for i in range(n_layers):
                        # 2. Suggest width for each layer
                        # We use a unique name for each layer's parameter, e.g., "n_units_l0"
                        units = trial.suggest_int(f"n_units_l{i}", 128, 1024, step=128)
                        hidden_layers.append(units)
        
                    # TODO: tune dropout parameter 01/16
                    params = {
                        "input_dim": ann_input_dimension, # Assuming ECFP4
                        "output_dim": 1,
                        "hidden_layers": hidden_layers,
                        "activation": "relu", # TODO:  go with relu instead 01/16
                        "learning_rate": trial.suggest_float("lr", 1e-5, 1e-2, log=True) #  TODO: keep fixed 01/16
                    }
                    model = self.create_classification_ann_model(params)
                    
                    # 2. Setup trial-specific checkpointing
                    checkpoint_callback = pl.callbacks.ModelCheckpoint(
                        dirpath=checkpoint_dir,
                        monitor="val_auc",
                        mode="max",
                        save_top_k=1
                    )


                    # 4. Train using your existing class logic
                    # Note: We pass the callbacks directly to the trainer inside _train_torch
                    self._train_torch(
                        model=model,
                        train_data=train_data,
                        val_data=val_data,
                        checkpointing=checkpoint_callback,
                        max_epochs=30, # Keep epochs low for optimization
                        # Add pruner to the trainer inside _train_torch if needed
                    )

                    score = checkpoint_callback.best_model_score
                    if score is None:
                        print(f"Warning: Trial {trial.number} did not produce a best_model_score. Check validation logs.")
                        return 0.0
                        
                    return score.item()
                # --- CHEMPROP MODEL --- #
                elif model_type == "chemprop":
                    params = {
                        "message_hidden_dim": trial.suggest_int("message_hidden_dim", 300, 2400, step=300),
                        "depth": trial.suggest_int("depth", 2, 6),
                        "ffn_num_layers": trial.suggest_int("ffn_num_layers", 1, 3),
                        "ffn_hidden_dim": trial.suggest_int("ffn_hidden_dim", 300, 2400, step=300),
                        "dropout": trial.suggest_float("dropout", 0.0, 0.4, step=0.05),
                        "lr": trial.suggest_float("lr", 1e-6, 1e-2, log=True)
                    }
                    
                    model = self.create_chemprop_model(params, global_features_length)

                    checkpoint_callback = pl.callbacks.ModelCheckpoint(
                        dirpath=checkpoint_dir,
                        monitor="val/roc",
                        mode="max",
                        save_top_k=1
                    )

                    self._train_torch(
                        model=model,
                        train_data=train_data,
                        val_data=val_data,
                        checkpointing=checkpoint_callback,
                        max_epochs=30
                    )

                # --- XGBOOST BRANCH ---
                elif model_type == "xgb":
                    X_train, y_train = train_data
                    num_pos = np.sum(y_train == 1)
                    num_neg = np.sum(y_train == 0)
                    spw = num_neg / num_pos if num_pos > 0 else 1.0

                    params: XGBClassificationConfig = {
                        "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
                        "max_depth": trial.suggest_int("max_depth", 5, 30),
                        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
                        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                        "gamma": trial.suggest_float("gamma", 1e-8, 1.0, log=True),
                        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                        "eval_metric": "auc",
                        "scale_pos_weight": spw,
                        "early_stopping_rounds": 50,
                    }
                    model = self.create_xg_boost_classification_model(params=params)
                    self.train_model(model=model, train_data=train_data, val_data=val_data, xgb_verbose=50)
                    model_path = os.path.join(checkpoint_dir, "best_xgb_model.json")
                    model.save_model(model_path)
    
                    # Retrieve the best score from the evaluation results
                    # The metric name must match params['eval_metric']
                    # TODO: links fishy verify this component
                    val_auc = model.best_score
                    return val_auc
                elif model_type == "random_forest":
                    params: RandomForestClassificationConfig = {
                        "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
                        "max_depth": trial.suggest_int("max_depth", 3, 12),
                        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                        "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
                        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
                        "random_state": 42,
                    }
                    model = self.create_random_forest_classification_model(params=params)
                    self.train_model(model=model, train_data=train_data, val_data=val_data)

                    # Evaluate on validation set to get AUC
                    eval_result = self.evaluate_model(model=model, test_data=val_data)
                    val_auc = eval_result.metrics.get("roc_auc", 0.0)
                    return val_auc
                elif model_type == "logistic_regression":
                    solver_penalty = trial.suggest_categorical(
                        "solver_penalty",
                        [
                            "liblinear_l1",
                            "liblinear_l2",
                            "saga_l1",
                            "saga_l2",
                            "saga_elasticnet",
                        ],
                    )

                    solver, penalty = solver_penalty.split("_", 1)

                    params = {
                        "solver": solver,
                        "penalty": penalty,
                        "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
                        "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                        "max_iter": trial.suggest_int("max_iter", 200, 1000),
                        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
                        "fit_intercept": True,
                        "random_state": 42,
                    }
                    if penalty == "elasticnet":
                        params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.0, 1.0)
                    model = self.create_logistic_regression_classification_model(params=params)

                    self.train_model(model=model, train_data=train_data, val_data=val_data)
                    
                    # Evaluate on validation set to get AUC
                    eval_result = self.evaluate_model(model=model, test_data=val_data)
                    val_auc = eval_result.metrics.get("roc_auc", 0.0)
                    return val_auc

                score = checkpoint_callback.best_model_score
                return score.item() if score is not None else 0.0

            # Create and run the study
            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=n_trials, callbacks=[save_callback], timeout=timeout)
            return study

    # ========================= #
    # DATA SPLITTING            #
    # ========================= #
    # TODO: enable split-agnostic stratified splitting
    # TODO: account for other similarities
    # TODO: have it return a numpy array?
    def stratified_80_10_10_split(self, molecules_data, random_state=42):
        np.random.seed(random_state)
        # Extract labels (assuming single-task classification)
        if isinstance(molecules_data[0], chemprop.data.MoleculeDatapoint):
            y = np.array([dp.y for dp in molecules_data], dtype=int)
        else:
            assert isinstance(molecules_data, list), "molecules_data must be a list."
            #dp[1] is the label
            y = np.array([dp[1] for dp in molecules_data], dtype=int)

        # First split: train (80%) vs temp (20%)
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
        train_idx, temp_idx = next(sss1.split(np.zeros(len(y)), y))

        # TODO: update this to make use of numpy optimizations:
        # ex: train_set = molecules_array[train_idx].tolist()
        train_set = [molecules_data[i] for i in train_idx]
        temp_set = [molecules_data[i] for i in temp_idx]
        temp_y = y[temp_idx]

        # Second split: valid (10%) vs test (10%) from temp (20%)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=random_state)
        valid_idx, test_idx = next(sss2.split(np.zeros(len(temp_y)), temp_y))

        valid_set = [temp_set[i] for i in valid_idx]
        test_set = [temp_set[i] for i in test_idx]
        return train_set, valid_set, test_set
    
    # TODO: need to make deterministic splitting more robust, read some interesting things about how it might not be
    def random_80_10_10_split(self, molecules_data: List[Any], random_state: int = 42):
        if not isinstance(molecules_data, list):
            raise TypeError("molecules_data must be a list.")
        
        n = len(molecules_data)
        if n < 3:
            raise ValueError(f"Need at least 3 items to split, got {n}.")
    
        # Using numpy's random generator for reproducibility and better shuffling
        # TODO: make robust accross different Numpy versions?
        rng = np.random.default_rng(random_state)
        
        # Creating a shuffled copy of the data
        shuffled_data = list(molecules_data)
        rng.shuffle(shuffled_data)
    
        n_train = int(round(0.8 * n))
        # Ensure val and test get at least 1 item if n is large enough
        n_val = max(1, int(round(0.1 * n)))
        
        # Ensure n_train doesn't swallow the whole list if n is small
        if n_train + n_val >= n:
            n_train = n - 2
            n_val = 1
    
        train_set = shuffled_data[:n_train]
        val_set = shuffled_data[n_train:n_train + n_val]
        test_set = shuffled_data[n_train + n_val:]
    
        return train_set, val_set, test_set

    # ========================= #
    # DATA PREP                 #
    # ========================= #
    # TODO: add option to not have the model featurizer
    def prep_chemprop_data(
        self,
        dataframe: pd.DataFrame,
        smiles_column: str,
        target_column: str,
        use_rdkit_features: bool = True
    ) -> List[torch.utils.data.Dataset]:
        smis = dataframe[smiles_column].values
        # TODO: make this agnositic
        ys = np.array([[1.] if x == 'Active' else [0.] for x in dataframe[target_column].values])
        all_data = []
        skipped_molecules = 0
        for i, (smi, act) in enumerate(zip(smis, ys)):
            try:
                dp = self._featurized_mol_for_chemprop(smi, act[0])
                if dp is not None:
                    if not use_rdkit_features:
                        import copy
                        dp = copy.copy(dp)  # shallow copy so we don't mutate the cached object
                        dp.x_d = None
                    all_data.append(dp)
                else:
                    print(f"Skipping row {i}")
                    skipped_molecules += 1
            except Exception as e:
                print(f"Error with SMILES string '{smi}': {e}. Skipping molecule.")
                print(f"Skipping row {i} due to error.")
                skipped_molecules += 1
                continue
        print(f"Total molecules skipped due to errors or bad data: {skipped_molecules}")
        return all_data

    @lru_cache(maxsize=10000)
    def _featurized_mol_for_chemprop(self, smi, label):
        molecule_featurizer = chemprop.featurizers.molecule.V1RDKit2DNormalizedFeaturizer()
        try:
            dp = chemprop.data.MoleculeDatapoint.from_smi(smi, [label])
            if dp.mol is None:
               print(f"Skipping invalid SMILES string: {smi}")
               return None
            # Assuming molecule_featurizer is accessible or passed in
            dp.x_d = molecule_featurizer(dp.mol)
            
            if np.isnan(dp.x_d).any() or np.isinf(dp.x_d).any():
               print(f"Skipping molecule with NaN/Inf values after featurization: {smi}")
               return None
            return dp
        except Exception:
             return None

    @lru_cache(maxsize=10000)
    def _featurized_mol_for_chemprop(self, smi, label):
        molecule_featurizer = chemprop.featurizers.molecule.V1RDKit2DNormalizedFeaturizer()
        try:
            dp = chemprop.data.MoleculeDatapoint.from_smi(smi, [label])
            if dp.mol is None:
               print(f"Skipping invalid SMILES string: {smi}")
               return None
            
            # Assuming molecule_featurizer is accessible or passed in
            dp.x_d = molecule_featurizer(dp.mol)
            
            if np.isnan(dp.x_d).any() or np.isinf(dp.x_d).any():
               print(f"Skipping molecule with NaN/Inf values after featurization: {smi}")
               return None
            return dp
        except Exception:
             return None


    # refactor to allow for different format
    # TODO: make use of GPU
    def prep_generic_classifier_data(
        self,
        dataframe: pd.DataFrame,
        smiles_column: str,
        target_column: str,
        fingerprint_type: ["ecfp4", "fcfp4", "ecfp6", "fcfp6", "maccs", "chemberta_77M"] = "ecfp4",
        chemprop_parity: bool = False #included so that we generate fingerprints only for molecules that chemprop can use
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        def get_fingerprint(fp_type):
            if fp_type == "chemberta_77M":
                return encoder.encode_chemberta_77M
            elif fp_type == "maccs":
                return encoder.encode_maccs
            else:
                return encoder.encode_morgan
        data_list = []
        encoder = SMILESEncoder(load_chemberta_77M=(fingerprint_type == "chemberta_77M"))
        skipped_molecules = 0
        # TODO: fix this, slow but suffices for such a small dataset
        for _, row in dataframe.iterrows():
            try:
                smi = row[smiles_column]
                label = 1.0 if row[target_column] == 'Active' else 0.0
                fingerprint = get_fingerprint(fingerprint_type)(smi)
                fingerprint = np.array(fingerprint, dtype=np.float32)
                if chemprop_parity:
                    temp = self._featurized_mol_for_chemprop(smi, label)
                    if temp is None:
                        # print the row number that is skipped
                        print(f"Skipping row {_}")
                        skipped_molecules += 1
                        continue
                data_list.append((fingerprint, np.array([label], dtype=np.float32)))
            except Exception as e:
                skipped_molecules+=1
                print(f"Error processing row with SMILES '{smi}': {e}. Skipping.")
                print(f"Skipping row {_}")
                continue
        print(f"Total molecules skipped due to errors or bad data: {skipped_molecules}")
        return data_list

    # ========================= #
    # UTILITIES                 #
    # ========================= #

    def load_model_ensemble(self, ensemble_dir: str, base_ensemble_path: str, num_models: int, model_type: str) -> List[Union[nn.Module, xgb.XGBModel]]:
        models = []
        for i in range(num_models):
            path = f"{ensemble_dir}/{base_ensemble_path}_{i}"
            manifest_path = os.path.join(path, "ensemble_manifest.json")
            if model_type == "chemprop":
                model = torch.load(path)
                model.eval()
                models.append(model)
            elif model_type == "ann":
                model = torch.load(path)
                model.eval()
                models.append(model)
            elif model_type == "xgb":
                model = xgb.XGBClassifier()
                model.load_model(path)
                models.append(model)
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
        return models

    # TODO: cleanup, implement DRY principles
    # --- Method for retrieving predicted values in evaluation step ---
    def _get_predicted_actual_pair(self, model, test_data):
        if isinstance(model, chemprop.models.MPNN):
            test_loader = chemprop.data.build_dataloader(chemprop.data.MoleculeDataset(test_data), num_workers=0, shuffle=False)
            with torch.inference_mode():
                temp_trainer = pl.Trainer(
                    logger=None,
                    enable_progress_bar=True,
                    accelerator="cpu",
                    devices=1
                )
                preds = temp_trainer.predict(model, test_loader)
            y_pred = np.concatenate(preds, axis=0)
            
            y_true = [t.y for t in test_data]

            return (y_pred, y_true)
        else:
            # Generic torch model
            test_loader = torch.utils.data.DataLoader(
                test_data,
                batch_size=64,
                shuffle=False,
                num_workers=0,
            )
            all_preds = []
            all_targets = []
            with torch.inference_mode():
                for batch in test_loader:
                    inputs, targets = batch
                    logits = model(inputs)
                    probs = torch.sigmoid(logits)
                    all_preds.append(probs.cpu().numpy())
                    all_targets.append(targets.cpu().numpy())
            y_pred = np.concatenate(all_preds, axis=0)
            y_true = np.concatenate(all_targets, axis=0)
            return (y_pred, y_true)

    # --- Method for unpacking tuples easily for xgboost models ---
    def _unpack_xy(self, data: XY, *, name: str) -> Tuple[Any, Any]:
        if not isinstance(data, tuple) or len(data) != 2:
            raise TypeError(f"{name} must be a tuple (X, y). Got: {type(data)}")
        X, y = data
        if X is None or y is None:
            raise ValueError(f"{name} must be (X, y) with both non-None.")
        return X, y
    
    # --- Class wrapper for general ANN classifier ---
    # TODO: refactor to be more general, allow different optimizer, loss functions, metrics
    # TODO: change private status
    class _ClassificationLightningWrapper(pl.LightningModule):
        def __init__(
            self,
            input_dim: int = 2048,
            hidden_layers: list[int] = None,
            output_dim: int = 1,
            activation: str = "relu",
            lr: float = 1e-3,
        ):
            super().__init__()
            if hidden_layers is None:
                hidden_layers = []
            self.save_hyperparameters()
    
            act_map = {
                "relu": nn.ReLU,
                "tanh": nn.Tanh,
                "sigmoid": nn.Sigmoid,
                "gelu": nn.GELU,
            }
            Act = act_map.get(activation, nn.ReLU)
    
            layers = nn.Sequential()
            sizes = [input_dim] + list(hidden_layers) + [output_dim]
            for i in range(len(sizes) - 1):
                layers.add_module(f"linear_{i}", nn.Linear(sizes[i], sizes[i + 1]))
                if i < len(sizes) - 2:
                    layers.add_module(f"activation_{i}", Act())
    
            self.model = layers
            self.lr = lr
            self.loss_fn = nn.BCEWithLogitsLoss()
    
            import torchmetrics
            self.val_auroc = torchmetrics.AUROC(task="binary")
            self.test_auroc = torchmetrics.AUROC(task="binary")
            self.val_prc = torchmetrics.AveragePrecision(task="binary")
            self.test_prc = torchmetrics.AveragePrecision(task="binary")
    
        def forward(self, x):
            return self.model(x)

        def training_step(self, batch, batch_idx):
            x, y = batch
            logits = self(x)
            loss = self.loss_fn(logits, y)
            self.log("train_loss", loss, prog_bar=True)
            return loss

        def configure_optimizers(self):
            # Adam is usually the best starting point for MLPs
            return torch.optim.Adam(self.parameters(), lr=self.lr)

        def validation_step(self, batch, batch_idx):
            x, y = batch
            logits = self(x)
            loss = self.loss_fn(logits, y)
            
            # Update and log AUC
            probs = torch.sigmoid(logits)
            self.val_auroc.update(probs, y.long())
            self.log("val_auc", self.val_auroc, on_step=False, on_epoch=True, prog_bar=True)

            # Update and log PRC
            self.val_prc.update(probs, y.long())
            self.log("val_prc", self.val_prc, on_step=False, on_epoch=True, prog_bar=True)
            return loss

        def test_step(self, batch, batch_idx):
            x, y = batch
            logits = self(x)
            probs = torch.sigmoid(logits)
            self.test_auroc.update(probs, y.long())
            self.log("test_auc", self.test_auroc, prog_bar=True)
            self.test_prc.update(probs, y.long())
            self.log("test_prc", self.test_prc, prog_bar=True)

    """
    # TODO: Implement schemnet model
    def create_schemnet_model(
        self,
        params: Optional[ParamDict] = None,
    ) -> None:
        print()
    """