# Reproducibility V5

## Objetivo

Executar a camada `V5` de validação de robustez operacional com:

- ataques procedurais executáveis;
- avaliação sob drift;
- defesa adaptativa via recalibração de threshold;
- validação cross-domain na dupla `CICIDS2017 <-> CICIDS2018`.

## Comando único

```bash
.venv/bin/python research_v5/run_v5_suite.py
```

## Outputs principais

- `research_v5/outputs/operational_final_benchmark.csv`
- `research_v5/outputs/operational_replay_results.csv`
- `research_v5/outputs/executable_attack_comparison.csv`
- `research_v5/outputs/drift_validation.csv`
- `research_v5/outputs/adaptive_defense_comparison.csv`
- `research_v5/outputs/cross_domain_results.csv`
- `research_v5/outputs/operational_claims.csv`
- `research_v5/outputs/paper_tables/`
- `research_v5/outputs/paper_figures/`

## Observações

- A V5 reaproveita os achados da V4 para selecionar candidatos.
- A execução reduz `max_rows` e `epochs` para manter a validação operacional reproduzível em tempo razoável.
