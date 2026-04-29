from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from huggingface_hub import hf_hub_download


DATASETS = {
    "cicids2017": {
        "type": "huggingface_files",
        "repo_id": "c01dsnap/CIC-IDS2017",
        "repo_type": "dataset",
        "files": [
            "Monday-WorkingHours.pcap_ISCX.csv",
            "Tuesday-WorkingHours.pcap_ISCX.csv",
            "Wednesday-workingHours.pcap_ISCX.csv",
            "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
            "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
            "Friday-WorkingHours-Morning.pcap_ISCX.csv",
            "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
            "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        ],
        "source_note": "Mirror publico no Hugging Face. A pagina oficial da UNB direciona para um formulario em cicresearch.ca que hoje retorna erro no servidor.",
    },
    "cicids2018": {
        "type": "huggingface_files",
        "repo_id": "abluva/CSE-CIC-IDS2018-V2",
        "repo_type": "dataset",
        "files": ["CSE-CIC-IDS-2018-V2.csv", "README.md"],
        "source_note": "Mirror publico no Hugging Face. A origem oficial continua registrada na AWS Open Data sob o bucket cse-cic-ids2018.",
    },
    "unsw_nb15": {
        "type": "huggingface_files",
        "repo_id": "wwydmanski/UNSW-NB15",
        "repo_type": "dataset",
        "files": ["train.parquet", "test.parquet", "README.md"],
        "postprocess": "merge_parquet_to_csv",
        "source_note": "Mirror publico no Hugging Face. A pagina oficial da UNSW publica o dataset via SharePoint; o link atual redireciona para autenticacao Microsoft.",
    },
    "ton_iot": {
        "type": "huggingface_files",
        "repo_id": "codymlewis/TON_IoT_network",
        "repo_type": "dataset",
        "files": ["train_test_network.csv", "README.md"],
        "source_note": "Mirror publico no Hugging Face. A pagina oficial da UNSW remete a SharePoint autenticado.",
    },
    "nab": {
        "type": "zip_url",
        "url": "https://codeload.github.com/numenta/NAB/zip/refs/heads/master",
        "archive_name": "NAB-master.zip",
        "extract_dir": "NAB-master",
        "source_note": "Origem oficial do repositorio GitHub da Numenta, que contem os CSVs do benchmark.",
    },
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_hf_files(dataset_name: str, spec: dict, target_dir: Path) -> list[Path]:
    downloaded: list[Path] = []
    ensure_dir(target_dir)
    for filename in spec["files"]:
        cached = hf_hub_download(
            repo_id=spec["repo_id"],
            repo_type=spec["repo_type"],
            filename=filename,
            local_dir=target_dir,
        )
        downloaded.append(Path(cached))
    if spec.get("postprocess") == "merge_parquet_to_csv":
        merge_unsw_to_csv(target_dir)
    return downloaded


def merge_unsw_to_csv(target_dir: Path) -> None:
    train_path = target_dir / "train.parquet"
    test_path = target_dir / "test.parquet"
    merged_path = target_dir / "unsw_nb15_merged.csv"
    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    merged = pd.concat(
        [
            train.assign(split="train"),
            test.assign(split="test"),
        ],
        ignore_index=True,
    )
    merged.to_csv(merged_path, index=False)


def download_zip(dataset_name: str, spec: dict, target_dir: Path) -> list[Path]:
    ensure_dir(target_dir)
    archive_path = target_dir / spec["archive_name"]
    if not archive_path.exists():
        urlretrieve(spec["url"], archive_path)
    extract_dir = target_dir / spec["extract_dir"]
    if not extract_dir.exists():
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(target_dir)
    return [archive_path, extract_dir]


def write_manifest(dataset_name: str, spec: dict, target_dir: Path, downloaded: list[Path]) -> None:
    manifest = {
        "dataset": dataset_name,
        "target_dir": str(target_dir),
        "source_note": spec["source_note"],
        "downloaded_files": [str(path) for path in downloaded],
    }
    with (target_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets required for CyberWarfare experiments.")
    parser.add_argument("--root", default="data/raw", help="Base directory where datasets will be stored.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        choices=sorted(DATASETS.keys()),
        default=sorted(DATASETS.keys()),
        help="Subset of datasets to download.",
    )
    args = parser.parse_args()

    root = Path(args.root)
    ensure_dir(root)

    for dataset_name in args.datasets:
        spec = DATASETS[dataset_name]
        target_dir = root / dataset_name
        if spec["type"] == "huggingface_files":
            downloaded = download_hf_files(dataset_name, spec, target_dir)
        elif spec["type"] == "zip_url":
            downloaded = download_zip(dataset_name, spec, target_dir)
        else:
            raise ValueError(f"Unsupported download spec: {spec['type']}")
        write_manifest(dataset_name, spec, target_dir, downloaded)
        print(f"[ok] {dataset_name} -> {target_dir}")


if __name__ == "__main__":
    main()
