# 3D Molecular Similarity

The pipeline enables three-dimensional molecular similarity evaluation based on charge density surface descriptors generated from xTB CPCM-X calculations. It is designed for ligand-based drug design tasks.

## Stages

1. Normalization of target and probe inputs
2. Optional generation of conformers for the probe
3. xTB CPCM-X .cosmo file generation (charge density surface)
4. Construction of local sigma profiles on a 3D grid 
   (reference: COSMOsim3D method, DOI: 10.1021/ci300205p)
5. Alignment of local sigma profiles of each probe candidate against the target
6. Similarity score output

## Supported molecular inputs

- .mol file (or directory containing .mol files)
- SMILES string (or .csv file with SMILES column)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

> [!NOTE]
> Install xTB separately (do not use conda, use git clone)
> https://github.com/grimme-lab/xtb.git (commit 6d44803 or later)

The pipeline expects the `xtb` executable to be available in `PATH`, or passed explicitly with `--xtb /path/to/xtb`.

## CLI

```bash
similarity-compare --help
```

### Main Arguments

- `--target`: target molecule as .mol or SMILES
- `--probe`: one probe molecule as .mol/SMILES or a set of molecules
             as .csv with SMILES/.mol files directory
- `--outdir`: directory for normalized inputs, conformers, .cosmo files, and logs
- `--jobs`: number of parallel xTB / alignment workers
- `--mode {std,rand}`: conformer embedding mode
- `--top-k`: number of selected probe conformers to evaluate
- `--cluster-cutoff`: RMS cutoff for Butina clustering
- `--seed`: random seed for RDKit embedding
- `--hydrogens {keep,add}`: hydrogen policy for .mol inputs
- `--xtb`: path to the `xtb` executable
- `--solvent`: CPCM-X solvent passed to xTB
- `--timeout`: xTB timeout in seconds
- `--keep-logs`: save `*.xtb.out` logs
- `--reuse`: reuse existing .cosmo files in the output directory

## Project Structure

- `src/similarity/input/`: input normalization and xTB .cosmo file parsing
- `src/similarity/conformers/`: conformer generator
- `src/similarity/surface/`: sigma averaging and surface array-like representation
- `src/similarity/metric/`: sigma-profile and similarity kernels
- `src/similarity/alignment/`: 3D alignment algorithm
- `src/similarity/pipeline/`: full workflow
- `src/similarity/cli/`: command-line entry point

## Quick Start

### 1. Compare molecules from .mol files

```bash
similarity-compare \
  --target data/aspirin.mol \
  --probe data/paracetamol.mol \
  --outdir runs/aspirin_vs_paracetamol \
  --top-k 3 \
  --hydrogens keep \
  --jobs 2
```

### 2. Compare molecules from SMILES

```bash
similarity-compare \
  --target "CC(=O)OC1=CC=CC=C1C(=O)O" \
  --probe "CC(=O)NC1=CC=C(O)C=C1" \
  --outdir runs/aspirin_vs_paracetamol_smiles \
  --top-k 3 \
  --jobs 2
```

### 3. Compare molecules (.mol file and a SMILES string or vice versa)

```bash
similarity-compare \
  --target data/aspirin.mol \
  --probe "CC(=O)NC1=CC=C(O)C=C1" \
  --outdir runs/aspirin_vs_paracetamol_smiles \
  --top-k 3 \
  --jobs 2
```

### 4. Compare one target (.mol/SMILES) against a CSV file with probe SMILES

```bash
similarity-compare \
  --target data/aspirin.mol \
  --probe probes.csv \
  --outdir runs/probe_csv_batch \
  --top-k 3 \
  --jobs 2
```

### 5. Compare one target (.mol/SMILES) against a directory of .mol probes

```bash
similarity-compare \
  --target data/aspirin.mol \
  --probe probe_dir \
  --outdir runs/probe_dir_batch \
  --top-k 3 \
  --jobs 2
```

## Output

Example summary of the (one target - one probe) run:

```text
Conformers:
  generated=100 selected=5

Candidates:
  input   sim=0.812345
  conf01  sim=0.845678
  conf02  sim=0.830111

Best:
  conf01  similarity=0.845678
```

For (one target - probe-set) run CSV summary is written:

Columns:

- `probe_name`
- `sim_max`
- `error`
