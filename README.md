# CyberWarfare Adversarial Robustness Baseline

Plataforma experimental completa para avaliar, atacar e endurecer detectores de anomalia aplicados a defesa cibernetica.

## Cobertura do baseline

- Dataset pipeline com windowing, extracao de features e suporte a datasets sinteticos ou CSVs no formato de fluxos/logs.
- Modelos baseline: `IsolationForest`, `OneClassSVM`, `Autoencoder`, `VariationalAutoencoder`, `LSTMAutoencoder`, `GRUSequenceDetector`, `TransformerSequenceDetector`.
- Threat model formal com objetivo, conhecimento, capacidade e restricoes operacionais/plausibilidade.
- Attack engine com ataques em feature space (`fgsm`, `pgd`, `constrained`), `noise_injection`, `mimicry` e `black_box`.
- Avaliacao limpa e sob ataque com `accuracy`, `precision`, `recall`, `auc`, `ASR`, `delta_recall`, `delta_auc`, `robust_accuracy`, magnitude de perturbacao, stealth e custo de evasao.
- Robustness enhancement com adversarial training, feature hardening, temporal smoothing e ensemble.
- Orquestracao reproduzivel por YAML, logging em JSON/CSV e analise com tabelas e graficos.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

## Execucao

Experimento baseline end-to-end:

```bash
.venv/bin/python scripts/run_experiment.py --config configs/baseline_experiment.yaml
```

Smoke test:

```bash
.venv/bin/python -m pytest tests/test_smoke.py
```

## Datasets

O pipeline aceita duas formas:

- `synthetic_temporal`: gera trafego/series temporais sinteticas para execucao imediata.
- `csv_flow`: carrega CSV com colunas de timestamp, host, destino, bytes, packets, duration, inter_arrival e label.

Os datasets publicos citados no baseline (`CICIDS2017`, `CICIDS2018`, `UNSW-NB15`, `TON_IoT`, `NAB`) podem ser ligados apontando `dataset.path` e o mapeamento de colunas no YAML.

## Saidas

Os resultados ficam em `outputs/<experiment_name>/`:

- `metrics.csv`
- `summary.json`
- `runs.jsonl`
- `roc_clean_vs_attack.png`
- `cost_vs_evasion.png`
