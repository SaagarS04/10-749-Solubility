from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import random
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger


SOURCE_URL = "https://zenodo.org/record/5172018/files/GDB17.50000000LL.smi.gz?download=1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonicalize(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def reservoir_sample(path: Path, size: int, seed: int) -> tuple[list[str], int]:
    rng = random.Random(seed)
    reservoir: list[str] = []
    observed = 0
    with gzip.open(path, "rt") as handle:
        for observed, line in enumerate(handle, start=1):
            smiles = line.strip().split()[0]
            if observed <= size:
                reservoir.append(smiles)
            else:
                replacement = rng.randrange(observed)
                if replacement < size:
                    reservoir[replacement] = smiles
    if observed < size:
        raise ValueError(f"Requested {size:,} molecules but source contains only {observed:,}")
    return reservoir, observed


def bigsoldb_molecules(path: Path) -> set[str]:
    frame = pd.read_csv(path, usecols=["solute_smiles", "solvent_smiles"])
    values = set(frame["solute_smiles"]).union(frame["solvent_smiles"])
    return {value for value in map(canonicalize, values) if value is not None}


def prepare(args: argparse.Namespace) -> dict:
    RDLogger.DisableLog("rdApp.*")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    overlap = bigsoldb_molecules(args.bigsoldb)
    print(f"loaded {len(overlap):,} canonical BigSolDB molecules for exclusion", flush=True)
    requested_from_source = args.molecules + args.oversample
    sampled, source_rows = reservoir_sample(args.source, requested_from_source, args.seed)
    print(
        f"sampled {len(sampled):,} candidates from {source_rows:,} source molecules",
        flush=True,
    )

    if args.workers == 1:
        canonical = map(canonicalize, sampled)
    else:
        context = mp.get_context("spawn")
        pool = context.Pool(args.workers)
        canonical = pool.imap(canonicalize, sampled, chunksize=1000)

    selected: list[str] = []
    seen: set[str] = set()
    invalid = duplicates = overlaps = 0
    try:
        for index, value in enumerate(canonical, start=1):
            if value is None:
                invalid += 1
            elif value in overlap:
                overlaps += 1
            elif value in seen:
                duplicates += 1
            else:
                seen.add(value)
                selected.append(value)
            if index % 100_000 == 0:
                print(f"canonicalized {index:,}/{len(sampled):,}; usable={len(selected):,}", flush=True)
    finally:
        if args.workers != 1:
            pool.close()
            pool.join()

    if len(selected) < args.molecules:
        raise RuntimeError(
            f"Only {len(selected):,} usable molecules remained; increase --oversample and rerun"
        )
    selected = selected[: args.molecules]
    rng = random.Random(args.seed)
    rng.shuffle(selected)
    validation_start = args.molecules - args.validation_molecules

    with gzip.open(args.output, "wt", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("smiles", "split"))
        for index, smiles in enumerate(selected):
            split = "validation" if index >= validation_start else "train"
            writer.writerow((smiles, split))

    manifest = {
        "source": str(args.source),
        "source_url": SOURCE_URL,
        "source_sha256": sha256(args.source),
        "source_rows": source_rows,
        "sampling": "uniform reservoir sampling followed by canonicalization and fixed-seed shuffle",
        "seed": args.seed,
        "requested_source_sample": requested_from_source,
        "invalid_after_sampling": invalid,
        "duplicates_after_canonicalization": duplicates,
        "excluded_bigsoldb_overlap": overlaps,
        "bigsoldb_exclusion_set_size": len(overlap),
        "train_molecules": validation_start,
        "validation_molecules": args.validation_molecules,
        "total_molecules": args.molecules,
        "output": str(args.output),
        "output_sha256": sha256(args.output),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2))
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a reproducible GDB-17 corpus for EnSol pretraining.")
    parser.add_argument("--source", type=Path, default=Path("data/raw/gdb17/GDB17.50000000LL.smi.gz"))
    parser.add_argument("--bigsoldb", type=Path, default=Path("data/processed/dataset.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/pretraining/gdb17_leadlike_2m.tsv.gz"))
    parser.add_argument("--manifest", type=Path, default=Path("data/pretraining/gdb17_leadlike_2m_manifest.json"))
    parser.add_argument("--molecules", type=int, default=2_000_000)
    parser.add_argument("--validation-molecules", type=int, default=20_000)
    parser.add_argument("--oversample", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.validation_molecules <= 0 or args.validation_molecules >= args.molecules:
        parser.error("--validation-molecules must be between zero and --molecules")
    return args


if __name__ == "__main__":
    print(json.dumps(prepare(parse_args()), indent=2))
