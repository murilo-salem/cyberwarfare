# Reproducibility V4

## Objetivo

Executar a camada final de publicação (`V4`) em cima dos artefatos já produzidos por `v2` e `v3`, além de rodar a defesa final `V4`.

## Pré-requisitos

- Python 3.12
- Ambiente `.venv` com dependências do projeto
- Artefatos já existentes de `v2` e `v3`:
  - `research_v3/outputs/stats_suite`
  - `research_v3/outputs/ablation_suite`
  - `research_v3/outputs/defensive_v21`
  - `outputs/*_v2`

## Comando único

```bash
.venv/bin/python research_v4/run_final_suite.py
```

## Outputs principais

- `research_v4/outputs/final_benchmark.csv`
- `research_v4/outputs/final_benchmark_by_dataset.csv`
- `research_v4/outputs/final_attack_comparison.csv`
- `research_v4/outputs/final_adv_training_comparison.csv`
- `research_v4/outputs/final_feature_hardening.csv`
- `research_v4/outputs/feature_audit_report.csv`
- `research_v4/outputs/claims_table.csv`
- `research_v4/outputs/paper_tables/`
- `research_v4/outputs/paper_figures/`
- `research_v4/outputs/appendix_tables/`

## Seeds e datasets

- Seeds base herdadas de `v3`: `11, 17, 23, 29, 41`
- Datasets: `cicids2017`, `cicids2018`, `unsw_nb15`, `ton_iot`, `nab`

## Observações

- A V4 não reexecuta toda a V3; ela consome seus outputs.
- A única execução nova obrigatória é a defesa final em `research_v4/outputs/final_defense`.
