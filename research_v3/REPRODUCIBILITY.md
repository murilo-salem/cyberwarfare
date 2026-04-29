# Reproducibility

## Environment

- Python: 3.12
- Commit hash: unavailable_not_a_git_repo
- Virtualenv: `.venv`

## Datasets

Dataset manifests are recorded below.

```json
{
  "cicids2017": {
    "dataset": "cicids2017",
    "target_dir": "data/raw/cicids2017",
    "source_note": "Mirror publico no Hugging Face. A pagina oficial da UNB direciona para um formulario em cicresearch.ca que hoje retorna erro no servidor.",
    "downloaded_files": [
      "data/raw/cicids2017/Monday-WorkingHours.pcap_ISCX.csv",
      "data/raw/cicids2017/Tuesday-WorkingHours.pcap_ISCX.csv",
      "data/raw/cicids2017/Wednesday-workingHours.pcap_ISCX.csv",
      "data/raw/cicids2017/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
      "data/raw/cicids2017/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
      "data/raw/cicids2017/Friday-WorkingHours-Morning.pcap_ISCX.csv",
      "data/raw/cicids2017/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
      "data/raw/cicids2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    ]
  },
  "nab": {
    "dataset": "nab",
    "target_dir": "data/raw/nab",
    "source_note": "Origem oficial do repositorio GitHub da Numenta, que contem os CSVs do benchmark.",
    "downloaded_files": [
      "data/raw/nab/NAB-master.zip",
      "data/raw/nab/NAB-master"
    ]
  },
  "unsw_nb15": {
    "dataset": "unsw_nb15",
    "target_dir": "data/raw/unsw_nb15",
    "source_note": "Mirror publico no Hugging Face. A pagina oficial da UNSW publica o dataset via SharePoint; o link atual redireciona para autenticacao Microsoft.",
    "downloaded_files": [
      "data/raw/unsw_nb15/train.parquet",
      "data/raw/unsw_nb15/test.parquet",
      "data/raw/unsw_nb15/README.md"
    ]
  },
  "cicids2018": {
    "dataset": "cicids2018",
    "target_dir": "data/raw/cicids2018",
    "source_note": "Mirror publico no Hugging Face. A origem oficial continua registrada na AWS Open Data sob o bucket cse-cic-ids2018.",
    "downloaded_files": [
      "data/raw/cicids2018/CSE-CIC-IDS-2018-V2.csv",
      "data/raw/cicids2018/README.md"
    ]
  },
  "ton_iot": {
    "dataset": "ton_iot",
    "target_dir": "data/raw/ton_iot",
    "source_note": "Mirror publico no Hugging Face. A pagina oficial da UNSW remete a SharePoint autenticado.",
    "downloaded_files": [
      "data/raw/ton_iot/train_test_network.csv",
      "data/raw/ton_iot/README.md"
    ]
  }
}
```

## Reproduction commands

```bash
.venv/bin/python research_v3/experiments/run_full_suite.py
.venv/bin/python research_v3/experiments/run_ablation_suite.py
.venv/bin/python research_v3/experiments/run_stats_suite.py
.venv/bin/python research_v3/experiments/run_defensive_v21.py
.venv/bin/python research_v3/experiments/reproduce_paper_tables.py
.venv/bin/python research_v3/experiments/reproduce_paper_figures.py
```
