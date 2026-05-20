from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import random
import urllib.request

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
MLFLOW_DB = BASE_DIR / "mlflow.db"
MLARTIFACTS_DIR = BASE_DIR / "mlartifacts"

EXPERIMENT_NAME = "parkinsons_deep_mlp_depth_experiments"
DEFAULT_SEEDS = [42, 123, 2026]

DATA_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/parkinsons/parkinsons.data"
)
DATA_FILE = DATA_DIR / "parkinsons.data"


@dataclass
class PreparedData:
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    data_info: dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experimentos Deep MLP para deteccao de Parkinson com MLflow."
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Roda apenas uma seed e menos epocas para teste rapido do pipeline.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def setup_directories() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    MLARTIFACTS_DIR.mkdir(exist_ok=True)


def sqlite_tracking_uri() -> str:
    return f"sqlite:///{MLFLOW_DB.as_posix()}"


def setup_mlflow() -> str:
    tracking_uri = sqlite_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        client.create_experiment(
            EXPERIMENT_NAME,
            artifact_location=MLARTIFACTS_DIR.as_uri(),
        )

    mlflow.set_experiment(EXPERIMENT_NAME)
    return tracking_uri


def download_dataset() -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    if not DATA_FILE.exists():
        print("Baixando dataset Parkinson's da UCI...")
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    return DATA_FILE


def load_dataset() -> pd.DataFrame:
    data_path = download_dataset()
    df = pd.read_csv(data_path)

    # The final number in the name identifies the recording, not the person.
    df["subject_id"] = df["name"].str.replace(r"_\d+$", "", regex=True)
    return df


def has_both_classes(values: np.ndarray) -> bool:
    return len(np.unique(values.astype(int))) == 2


def find_group_split(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    max_attempts: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    for attempt in range(max_attempts):
        split_seed = seed + attempt
        outer_split = GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=split_seed
        )
        train_val_idx, test_idx = next(outer_split.split(x, y, groups))

        inner_split = GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=split_seed + 10_000
        )
        train_idx_rel, val_idx_rel = next(
            inner_split.split(
                x[train_val_idx],
                y[train_val_idx],
                groups[train_val_idx],
            )
        )

        train_idx = train_val_idx[train_idx_rel]
        val_idx = train_val_idx[val_idx_rel]

        if (
            has_both_classes(y[train_idx])
            and has_both_classes(y[val_idx])
            and has_both_classes(y[test_idx])
        ):
            return train_idx, val_idx, test_idx, split_seed

    raise RuntimeError(
        "Nao foi possivel encontrar uma divisao treino/validacao/teste "
        "com as duas classes em todos os conjuntos."
    )


def split_and_preprocess(df: pd.DataFrame, seed: int) -> PreparedData:
    feature_columns = [
        column for column in df.columns if column not in ["name", "status", "subject_id"]
    ]

    x = df[feature_columns].to_numpy(dtype=np.float32)
    y = df["status"].to_numpy(dtype=np.float32)
    groups = df["subject_id"].to_numpy()

    train_idx, val_idx, test_idx, split_seed = find_group_split(x, y, groups, seed)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x[train_idx]).astype(np.float32)
    x_val = scaler.transform(x[val_idx]).astype(np.float32)
    x_test = scaler.transform(x[test_idx]).astype(np.float32)

    y_train = y[train_idx].astype(np.float32).reshape(-1, 1)
    y_val = y[val_idx].astype(np.float32).reshape(-1, 1)
    y_test = y[test_idx].astype(np.float32).reshape(-1, 1)

    data_info = {
        "feature_columns": feature_columns,
        "seed": seed,
        "split_seed": split_seed,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": len(test_idx),
        "train_subjects": len(np.unique(groups[train_idx])),
        "val_subjects": len(np.unique(groups[val_idx])),
        "test_subjects": len(np.unique(groups[test_idx])),
        "train_positive_rate": float(y_train.mean()),
        "val_positive_rate": float(y_val.mean()),
        "test_positive_rate": float(y_test.mean()),
    }

    return PreparedData(
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        scaler=scaler,
        data_info=data_info,
    )


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


class DeepMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_layers: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim

        for units in hidden_layers:
            layers.append(nn.Linear(current_dim, units))
            layers.append(nn.LayerNorm(units))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = units

        layers.append(nn.Linear(current_dim, 1))
        self.network = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_true_int = y_true.astype(int).ravel()
    probabilities = probabilities.ravel()
    y_pred = (probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true_int, y_pred),
        "precision": precision_score(y_true_int, y_pred, zero_division=0),
        "recall": recall_score(y_true_int, y_pred, zero_division=0),
        "f1": f1_score(y_true_int, y_pred, zero_division=0),
        "threshold": threshold,
    }

    if len(np.unique(y_true_int)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true_int, probabilities)
        metrics["average_precision"] = average_precision_score(y_true_int, probabilities)
    else:
        metrics["roc_auc"] = np.nan
        metrics["average_precision"] = np.nan

    return metrics


def find_best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    thresholds = np.linspace(0.10, 0.90, 81)
    best_threshold = 0.50
    best_f1 = -1.0

    for threshold in thresholds:
        current_f1 = f1_score(
            y_true.astype(int).ravel(),
            (probabilities.ravel() >= threshold).astype(int),
            zero_division=0,
        )
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = float(threshold)

    return best_threshold


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_probabilities = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            probabilities = torch.sigmoid(logits)

            total_loss += loss.item() * x_batch.size(0)
            all_targets.append(y_batch.cpu().numpy())
            all_probabilities.append(probabilities.cpu().numpy())

    y_true = np.vstack(all_targets)
    probabilities = np.vstack(all_probabilities)
    avg_loss = total_loss / len(loader.dataset)

    return avg_loss, y_true, probabilities


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = criterion(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x_batch.size(0)

    return total_loss / len(loader.dataset)


def save_confusion_matrix(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    artifact_name: str,
) -> Path:
    y_pred = (probabilities.ravel() >= threshold).astype(int)
    y_true_int = y_true.ravel().astype(int)

    matrix = confusion_matrix(y_true_int, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=["Saudavel", "Parkinson"]
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Matriz de confusao - threshold={threshold:.2f}")
    fig.tight_layout()

    path = RESULTS_DIR / artifact_name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    artifact_name: str,
) -> Path:
    output = pd.DataFrame(
        {
            "y_true": y_true.ravel().astype(int),
            "probability_parkinson": probabilities.ravel(),
            "y_pred": (probabilities.ravel() >= threshold).astype(int),
        }
    )
    path = RESULTS_DIR / artifact_name
    output.to_csv(path, index=False)
    return path


def save_model_bundle(
    model: nn.Module,
    prepared: PreparedData,
    config: dict,
    threshold: float,
    artifact_name: str,
) -> Path:
    path = RESULTS_DIR / artifact_name
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": prepared.x_train.shape[1],
            "hidden_layers": config["hidden_layers"],
            "dropout": config["dropout"],
            "threshold": threshold,
            "feature_columns": prepared.data_info["feature_columns"],
            "scaler_mean": prepared.scaler.mean_,
            "scaler_scale": prepared.scaler.scale_,
        },
        path,
    )
    return path


def log_metric_if_valid(name: str, value: float, step: int | None = None) -> None:
    if value is not None and not np.isnan(value):
        mlflow.log_metric(name, float(value), step=step)


def run_experiment(
    config: dict,
    prepared: PreparedData,
    device: torch.device,
    seed: int,
) -> dict[str, float | str | int]:
    set_seed(seed)

    batch_size = config["batch_size"]
    train_loader = make_loader(
        prepared.x_train, prepared.y_train, batch_size, shuffle=True, seed=seed
    )
    val_loader = make_loader(
        prepared.x_val, prepared.y_val, batch_size, shuffle=False, seed=seed
    )
    test_loader = make_loader(
        prepared.x_test, prepared.y_test, batch_size, shuffle=False, seed=seed
    )

    model = DeepMLP(
        input_dim=prepared.x_train.shape[1],
        hidden_layers=config["hidden_layers"],
        dropout=config["dropout"],
    ).to(device)

    positives = float(prepared.y_train.sum())
    negatives = float(len(prepared.y_train) - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    run_name = f"{config['depth_name']}_seed_{seed}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "model_type": "Deep MLP",
                "depth_name": config["depth_name"],
                "hidden_layers": str(config["hidden_layers"]),
                "depth_hidden_layers": len(config["hidden_layers"]),
                "dropout": config["dropout"],
                "learning_rate": config["learning_rate"],
                "weight_decay": config["weight_decay"],
                "batch_size": batch_size,
                "max_epochs": config["epochs"],
                "patience": config["patience"],
                "optimizer": "AdamW",
                "loss": "BCEWithLogitsLoss",
                "pos_weight": float(pos_weight.item()),
                "device": str(device),
                "input_features": prepared.x_train.shape[1],
                "split_strategy": "GroupShuffleSplit by subject_id",
                **{
                    key: value
                    for key, value in prepared.data_info.items()
                    if key != "feature_columns"
                },
            }
        )

        for epoch in range(1, config["epochs"] + 1):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_true, val_probabilities = evaluate(
                model, val_loader, criterion, device
            )
            val_metrics = calculate_metrics(val_true, val_probabilities, threshold=0.5)

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            for metric_name, metric_value in val_metrics.items():
                log_metric_if_valid(f"val_{metric_name}_thr_0_5", metric_value, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= config["patience"]:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        val_loss, val_true, val_probabilities = evaluate(
            model, val_loader, criterion, device
        )
        best_threshold = find_best_threshold(val_true, val_probabilities)
        val_metrics = calculate_metrics(val_true, val_probabilities, best_threshold)

        test_loss, test_true, test_probabilities = evaluate(
            model, test_loader, criterion, device
        )
        test_metrics = calculate_metrics(test_true, test_probabilities, best_threshold)

        mlflow.log_metric("best_val_loss", best_val_loss)
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_metric("decision_threshold", best_threshold)
        mlflow.log_metric("final_val_loss", val_loss)
        mlflow.log_metric("test_loss", test_loss)

        for metric_name, metric_value in val_metrics.items():
            log_metric_if_valid(f"final_val_{metric_name}", metric_value)
        for metric_name, metric_value in test_metrics.items():
            log_metric_if_valid(f"test_{metric_name}", metric_value)

        cm_path = save_confusion_matrix(
            test_true,
            test_probabilities,
            best_threshold,
            f"confusion_matrix_{run_name}.png",
        )
        predictions_path = save_predictions(
            test_true,
            test_probabilities,
            best_threshold,
            f"predictions_{run_name}.csv",
        )
        model_path = save_model_bundle(
            model,
            prepared,
            config,
            best_threshold,
            f"model_bundle_{run_name}.pth",
        )

        preprocessing_path = RESULTS_DIR / f"preprocessing_{run_name}.json"
        preprocessing_path.write_text(
            json.dumps(
                {
                    "feature_columns": prepared.data_info["feature_columns"],
                    "scaler_mean": prepared.scaler.mean_.tolist(),
                    "scaler_scale": prepared.scaler.scale_.tolist(),
                    "threshold": best_threshold,
                    "data_info": prepared.data_info,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        mlflow.log_artifact(str(cm_path), artifact_path="plots")
        mlflow.log_artifact(str(predictions_path), artifact_path="predictions")
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(preprocessing_path), artifact_path="preprocessing")

        return {
            "run_name": run_name,
            "depth_name": config["depth_name"],
            "seed": seed,
            "split_seed": prepared.data_info["split_seed"],
            "hidden_layers": str(config["hidden_layers"]),
            "depth_hidden_layers": len(config["hidden_layers"]),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "decision_threshold": best_threshold,
            "test_loss": test_loss,
            **{f"test_{key}": value for key, value in test_metrics.items()},
        }


def build_experiment_configs(args: argparse.Namespace) -> list[dict]:
    base_configs = [
        {
            "depth_name": "depth_1",
            "hidden_layers": [32],
            "dropout": 0.20,
            "learning_rate": 0.001,
            "weight_decay": 1e-4,
            "batch_size": 16,
        },
        {
            "depth_name": "depth_2",
            "hidden_layers": [64, 32],
            "dropout": 0.20,
            "learning_rate": 0.001,
            "weight_decay": 1e-4,
            "batch_size": 16,
        },
        {
            "depth_name": "depth_3",
            "hidden_layers": [128, 64, 32],
            "dropout": 0.25,
            "learning_rate": 0.001,
            "weight_decay": 1e-4,
            "batch_size": 16,
        },
        {
            "depth_name": "depth_4",
            "hidden_layers": [128, 64, 32, 16],
            "dropout": 0.25,
            "learning_rate": 0.001,
            "weight_decay": 1e-4,
            "batch_size": 16,
        },
        {
            "depth_name": "depth_5",
            "hidden_layers": [256, 128, 64, 32, 16],
            "dropout": 0.30,
            "learning_rate": 0.0008,
            "weight_decay": 1e-4,
            "batch_size": 16,
        },
    ]

    for config in base_configs:
        config["epochs"] = args.epochs
        config["patience"] = args.patience

    return base_configs


def aggregate_results(results: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    detailed = pd.DataFrame(results).sort_values(
        by=["depth_hidden_layers", "seed"], ascending=[True, True]
    )

    summary = (
        detailed.groupby(
            ["depth_name", "depth_hidden_layers", "hidden_layers"], as_index=False
        )
        .agg(
            runs=("run_name", "count"),
            test_accuracy_mean=("test_accuracy", "mean"),
            test_accuracy_std=("test_accuracy", "std"),
            test_precision_mean=("test_precision", "mean"),
            test_precision_std=("test_precision", "std"),
            test_recall_mean=("test_recall", "mean"),
            test_recall_std=("test_recall", "std"),
            test_f1_mean=("test_f1", "mean"),
            test_f1_std=("test_f1", "std"),
            test_roc_auc_mean=("test_roc_auc", "mean"),
            test_roc_auc_std=("test_roc_auc", "std"),
            test_average_precision_mean=("test_average_precision", "mean"),
            test_average_precision_std=("test_average_precision", "std"),
            best_epoch_mean=("best_epoch", "mean"),
            decision_threshold_mean=("decision_threshold", "mean"),
        )
        .sort_values(by="test_f1_mean", ascending=False)
    )

    return detailed, summary


def save_depth_comparison_plot(summary: pd.DataFrame) -> Path:
    ordered = summary.sort_values(by="depth_hidden_layers")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        ordered["depth_name"],
        ordered["test_f1_mean"],
        yerr=ordered["test_f1_std"].fillna(0),
        capsize=5,
        color="#2F6F8F",
    )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Profundidade da rede")
    ax.set_ylabel("F1-score medio no teste")
    ax.set_title("Comparacao de profundidade da Deep MLP")
    fig.tight_layout()

    path = RESULTS_DIR / "depth_comparison_f1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def log_comparison_summary(
    detailed_path: Path,
    summary_path: Path,
    plot_path: Path,
    seeds: list[int],
) -> None:
    summary = pd.read_csv(summary_path)
    best = summary.iloc[0]

    with mlflow.start_run(run_name="comparison_summary"):
        mlflow.log_param("seeds", str(seeds))
        mlflow.log_param("total_runs", int(summary["runs"].sum()))
        mlflow.log_param("best_depth_name", best["depth_name"])
        mlflow.log_param("best_hidden_layers", best["hidden_layers"])
        mlflow.log_metric("best_mean_test_f1", float(best["test_f1_mean"]))
        mlflow.log_metric("best_std_test_f1", float(best["test_f1_std"]))
        mlflow.log_metric("best_mean_test_roc_auc", float(best["test_roc_auc_mean"]))
        mlflow.log_artifact(str(detailed_path), artifact_path="comparison")
        mlflow.log_artifact(str(summary_path), artifact_path="comparison")
        mlflow.log_artifact(str(plot_path), artifact_path="comparison")


def main() -> None:
    args = parse_args()
    if args.quick:
        args.seeds = [42]
        args.epochs = min(args.epochs, 60)
        args.patience = min(args.patience, 10)

    setup_directories()
    tracking_uri = setup_mlflow()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo usado: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    df = load_dataset()
    experiment_configs = build_experiment_configs(args)

    print(f"Total de registros: {len(df)}")
    print(f"Seeds usadas: {args.seeds}")
    print(f"MLflow tracking URI: {tracking_uri}")

    results = []
    for seed in args.seeds:
        prepared = split_and_preprocess(df, seed)
        print(
            "\nDivisao por pessoa "
            f"(seed={seed}, split_seed={prepared.data_info['split_seed']}): "
            f"treino={prepared.data_info['train_subjects']} sujeitos, "
            f"validacao={prepared.data_info['val_subjects']} sujeitos, "
            f"teste={prepared.data_info['test_subjects']} sujeitos"
        )

        for config in experiment_configs:
            print(
                f"Rodando: {config['depth_name']} seed={seed} "
                f"{config['hidden_layers']}"
            )
            result = run_experiment(config, prepared, device, seed)
            results.append(result)
            print(
                f"{result['run_name']} | "
                f"F1={result['test_f1']:.4f} | "
                f"Accuracy={result['test_accuracy']:.4f} | "
                f"ROC-AUC={result['test_roc_auc']:.4f}"
            )

    detailed, summary = aggregate_results(results)
    detailed_path = RESULTS_DIR / "experiment_runs.csv"
    summary_path = RESULTS_DIR / "experiment_summary_by_depth.csv"
    detailed.to_csv(detailed_path, index=False)
    summary.to_csv(summary_path, index=False)

    plot_path = save_depth_comparison_plot(summary)
    log_comparison_summary(detailed_path, summary_path, plot_path, args.seeds)

    print("\nResumo agregado por profundidade")
    print(
        summary[
            [
                "depth_name",
                "depth_hidden_layers",
                "hidden_layers",
                "runs",
                "test_accuracy_mean",
                "test_f1_mean",
                "test_f1_std",
                "test_roc_auc_mean",
            ]
        ].to_string(index=False)
    )
    print(f"\nResumo detalhado salvo em: {detailed_path}")
    print(f"Resumo agregado salvo em: {summary_path}")
    print(f"Grafico salvo em: {plot_path}")
    print("\nPara abrir o MLflow:")
    print("mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000")


if __name__ == "__main__":
    main()
