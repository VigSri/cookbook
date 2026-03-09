from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import training.utils.config as config_module
import training.utils.infra as infra_module
from fireworks.training.sdk.deployment import DeploymentConfig
from fireworks.training.sdk.trainer import TrainerJobManager, TrainingShapeProfile


def test_to_deployment_config_includes_extra_values():
    deploy_cfg = config_module.DeployConfig(
        deployment_id="dep-123",
        deployment_region="US_OHIO_1",
        extra_values={"priorityClass": "deployment"},
    )

    deployment_config = deploy_cfg.to_deployment_config(
        "accounts/test/models/qwen3-4b",
        config_module.InfraConfig(),
    )

    assert isinstance(deployment_config, DeploymentConfig)
    assert deployment_config.deployment_id == "dep-123"
    assert deployment_config.region == "US_OHIO_1"
    assert deployment_config.disable_speculative_decoding is True
    assert deployment_config.extra_values == {"priorityClass": "deployment"}


def test_create_trainer_job_sets_pinned_training_shape_ref_and_shape_fields():
    captured: dict[str, object] = {}

    class FakeRlorMgr:
        def create_and_wait(self, config):
            captured["config"] = config
            return SimpleNamespace(job_id="job-123")

    profile = TrainingShapeProfile(
        training_shape_version="shape-v1",
        trainer_image_tag="trainer:1",
        max_supported_context_length=8192,
        node_count=2,
        deployment_shape_version="accounts/fw/deploymentShapes/ds-x/versions/1",
        deployment_image_tag="deploy:1",
        accelerator_type="NVIDIA_H100_80GB",
        accelerator_count=8,
        base_model_weight_precision="bf16",
        pipeline_parallelism=1,
    )

    endpoint = infra_module.create_trainer_job(
        FakeRlorMgr(),
        base_model="accounts/test/models/qwen3-4b",
        infra=infra_module.InfraConfig(region="US_VIRGINIA_1"),
        profile=profile,
        grad_accum=4,
    )

    config = captured["config"]
    assert endpoint.job_id == "job-123"
    assert config.gradient_accumulation_steps == 4
    assert config.training_shape_ref == "shape-v1"
    assert config.accelerator_type == "NVIDIA_H100_80GB"
    assert config.accelerator_count == 8
    assert config.custom_image_tag == "trainer:1"
    assert config.node_count == 2
    assert config.max_context_length == 8192


def test_create_trainer_job_serializes_training_shape_ref_with_installed_sdk():
    captured: dict[str, object] = {}

    class FakeRlorMgr:
        def create_and_wait(self, config):
            captured["config"] = config
            return SimpleNamespace(job_id="job-123")

    profile = TrainingShapeProfile(
        training_shape_version="accounts/test/trainingShapes/ts/versions/v1",
        trainer_image_tag="trainer:1",
        max_supported_context_length=8192,
        node_count=2,
        deployment_shape_version="accounts/fw/deploymentShapes/ds-x/versions/1",
        deployment_image_tag="deploy:1",
        accelerator_type="NVIDIA_H100_80GB",
        accelerator_count=8,
        base_model_weight_precision="bf16",
        pipeline_parallelism=1,
    )

    infra_module.create_trainer_job(
        FakeRlorMgr(),
        base_model="accounts/test/models/qwen3-4b",
        infra=infra_module.InfraConfig(region="US_VIRGINIA_1"),
        profile=profile,
        grad_accum=4,
    )

    mgr = TrainerJobManager(
        api_key="test-key", account_id="test-account", base_url="https://unit.test"
    )
    with patch("fireworks.training.sdk.trainer.request_with_retries") as mock_req:
        resp = MagicMock()
        resp.ok = True
        resp.status_code = 200
        resp.json.return_value = {"name": "accounts/test/rlorTrainerJobs/job-1"}
        mock_req.return_value = resp

        mgr._create(captured["config"])

    url = mock_req.call_args[0][1]
    assert "trainingShape=" in url
    assert "accounts%2Ftest%2FtrainingShapes%2Fts%2Fversions%2Fv1" in url
