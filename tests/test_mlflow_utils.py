import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from utils.mlflow_utils import (
    generate_run_name,
    get_experiment_name,
    get_tracking_uri,
    init_mlflow,
    log_standard_params,
)


def test_get_tracking_uri_prefers_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:15000")
    assert get_tracking_uri({"tracking_uri": "http://localhost:5000"}) == "http://localhost:15000"


def test_get_tracking_uri_uses_params_when_env_unset(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert get_tracking_uri({"tracking_uri": "http://localhost:5000"}) == "http://localhost:5000"


def test_init_mlflow_sets_tracking_uri_and_experiment(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with patch("mlflow.set_tracking_uri") as mock_set_uri, patch(
        "mlflow.set_experiment"
    ) as mock_set_exp:
        uri = init_mlflow({"tracking_uri": "http://localhost:5000"}, experiment_name="ayasy/canmirgu")
        assert uri == "http://localhost:5000"
        mock_set_uri.assert_called_once_with("http://localhost:5000")
        mock_set_exp.assert_called_once_with("ayasy/canmirgu")


def test_get_experiment_name():
    assert get_experiment_name({"experiment": "ayasy/canmirgu"}) == "ayasy/canmirgu"
    assert get_experiment_name({}, default="fallback") == "fallback"


def test_generate_run_name_styles():
    params = {
        "dataset": {"name": "CAN-MIRGU"},
        "split": {"strategy": "stratified_random"},
        "training": {"tct_ids": {"epochs": 50, "batch_size": 32, "learning_rate": 0.001}},
        "federated": {"num_rounds": 20, "num_clients": 5, "local_epochs": 2, "batch_size": 32},
        "mlflow": {"run_name_style": "descriptive"},
    }
    assert generate_run_name("tct_ids", params, style="descriptive").startswith(
        "tct_ids_can-mirgu_stratified_random_"
    )
    assert generate_run_name("tct_ids", params, is_federated=True, style="descriptive").startswith(
        "fl_tct_ids_can-mirgu_r20-c5-ep2_"
    )
    assert generate_run_name("tct_ids", params, style="compact").startswith(
        "tct_ids_can-mirgu_"
    )
    assert generate_run_name("tct_ids", params, style="hyperparam").startswith(
        "tct_ids_ep50_bs32_lr0.001_"
    )


def test_log_standard_params():
    params = {
        "dataset": {"name": "CAN-MIRGU", "variant": "extended"},
        "split": {"strategy": "stratified_random", "window_size": 64},
        "model": {"mlp": {"can_id_bits": 11}},
        "training": {"mlp": {"batch_size": 32, "epochs": 50}},
        "federated": {"num_clients": 5, "num_rounds": 20},
    }
    with patch("mlflow.log_params") as mock_log:
        log_standard_params("mlp", model=None, params=params, is_federated=True)
        mock_log.assert_called_once()
        logged = mock_log.call_args[0][0]
        assert logged["model_name"] == "mlp"
        assert logged["dataset.name"] == "CAN-MIRGU"
        assert logged["split.window_size"] == "64"
        assert logged["model.can_id_bits"] == "11"
        assert logged["training.epochs"] == "50"
        assert logged["federated.num_clients"] == "5"
        assert logged["fl_strategy"] == "FedAvg"
