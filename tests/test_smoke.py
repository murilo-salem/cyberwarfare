from cyberwarfare.framework import ExperimentConfig, ExperimentRunner


def test_end_to_end_smoke(tmp_path):
    config = ExperimentConfig.load("configs/baseline_experiment.yaml")
    config.experiment_name = "pytest_smoke"
    config.output_dir = str(tmp_path)
    config.dataset["samples"] = 1200
    config.models = config.models[:3]
    config.attacks = config.attacks[:3]
    result = ExperimentRunner(config).run()
    assert (tmp_path / "pytest_smoke" / "metrics.csv").exists()
    assert (tmp_path / "pytest_smoke" / "summary.json").exists()
    assert result["rows"]
