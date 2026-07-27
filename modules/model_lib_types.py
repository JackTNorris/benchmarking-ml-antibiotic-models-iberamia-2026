from typing import Any, Dict, Mapping, Optional, TypedDict, List, Literal, Union

# ---- Configuration TypedDicts -----------------------------------------------
class AnnConfig(TypedDict, total=False):
    input_dim: int
    output_dim: int
    hidden_layers: List[int]
    activation: Literal["relu", "tanh", "sigmoid", "gelu"] 


class XGBRegressionConfig(TypedDict, total=False):
    objective: str
    colsample_bytree: float
    learning_rate: float
    max_depth: int
    alpha: float
    n_estimators: int
    early_stopping_rounds: Optional[int]
    eval_metric: Optional[str]
    device: Optional[str]
    scale_pos_weight: Optional[float]


class XGBClassificationConfig(TypedDict, total=False):
    objective: str
    colsample_bytree: float
    learning_rate: float
    max_depth: int
    alpha: float
    n_estimators: int
    early_stopping_rounds: Optional[int]
    eval_metric: Optional[str]
    device: Optional[str]
    scale_pos_weight: Optional[float]
    min_child_weight: Optional[int]


class ChempropConfig(TypedDict, total=False):
    depth: int
    message_hidden_dim: int
    ffn_hidden_dim: Optional[int]
    ffn_num_layers: int
    dropout: float
    lr: float

class LogisticRegressionConfig(TypedDict, total=False):
    penalty: Literal['l1', 'l2', 'elasticnet', None]
    dual: bool
    tol: float
    C: float  # Inverse of regularization strength
    fit_intercept: bool
    intercept_scaling: float
    class_weight: Optional[Union[dict, Literal['balanced']]]
    random_state: Optional[int]
    solver: Literal['lbfgs', 'liblinear', 'newton-cg', 'newton-cholesky', 'sag', 'saga']
    max_iter: int
    multi_class: Literal['auto', 'ovr', 'multinomial']
    verbose: int
    warm_start: bool
    n_jobs: Optional[int]
    l1_ratio: Optional[float]  # Only used if penalty='elasticnet'

class RandomForestClassificationConfig(TypedDict, total=False):
    n_estimators: int
    criterion: Literal['gini', 'entropy', 'log_loss']
    max_depth: Optional[int]
    min_samples_split: Union[int, float]
    min_samples_leaf: Union[int, float]
    min_weight_fraction_leaf: float
    max_features: Optional[Union[int, float, Literal['sqrt', 'log2']]]
    max_leaf_nodes: Optional[int]
    min_impurity_decrease: float
    bootstrap: bool
    oob_score: bool
    n_jobs: Optional[int]
    random_state: Optional[int]
    verbose: int
    warm_start: bool
    class_weight: Optional[Union[dict, list[dict], Literal['balanced', 'balanced_subsample']]]
    ccp_alpha: float  # Complexity parameter used for Minimal Cost-Complexity Pruning
    max_samples: Optional[Union[int, float]]


# Common alias for parameter dictionaries
ParamDict = Mapping[str, Any]