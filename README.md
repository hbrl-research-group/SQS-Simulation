# High-Throughput SQS Simulation Pipeline

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An automated, high-throughput computational pipeline for generating, relaxing, and evaluating doped materials using Special Quasi-random Structures (SQS) and state-of-the-art Machine Learning Interatomic Potentials (MLIPs). 

Developed by the [Han-Bo-Ram Lee Research Group](https://github.com/hbrl-research-group).

## 🔬 Overview

This repository provides an end-to-end toolkit to scale up quantum materials discovery, bypassing computationally expensive DFT relaxations. It is currently configured for the systematic evaluation of high-k dielectric HfO₂ doping. 

The pipeline facilitates the high-throughput screening of multiple dopants (Y, Ce, La, Si, Ti, Al) across various polymorphs and concentrations to optimize ferroelectric stability and band gap properties.

**Core Pipeline:**
1. **Base Generation:** Fetch stable host structures via the Materials Project API.
2. **Expansion:** Generate highly customizable supercells.
3. **SQS Doping:** Implement exact-stoichiometry doping and statistical disorder using ATAT's Monte Carlo SQS (`mcsqs`) algorithm.
4. **Fast Relaxation:** Achieve DFT-level structural relaxations in minutes using the **SevenNet** graph neural network potential.
5. **Property Prediction:** Screen relaxed structures for advanced properties (MBJ bandgap, formation energy, dielectric constant, and mechanical moduli) using **ALIGNN**.

---

## 📂 Project Structure

```text
SQS-Simulation/
├── 01_base_structures/       # Materials Project API retrieval
├── 02_supercell/             # Pymatgen supercell expansion
├── 03_sqs/                   # mcsqs subprocess execution
├── 04_relaxation/            # SevenNet/ASE FIRE optimization
├── 05_analysis_alignn/       # ALIGNN multi-property inference
├── environment.yml           # Conda/uv environment specifications
└── README.md                 # Project documentation
```

---

## Installation & Prerequisites

### 1. System Requirements
* **ATAT (Alloy Theoretic Automated Toolkit):** You must have ATAT installed on your system and the `mcsqs` binary added to your system `PATH` for Step 03 to function.
* **Materials Project API Key:** Required for Step 01.

### 2. Python Environment Setup
We recommend using Conda or `uv` to handle the complex dependencies (PyTorch, DGL, Pymatgen).

```bash
# Using conda
conda env create -f environment.yml
conda activate sqs-sim-env

# Export your API Key
export MP_API_KEY="your_api_key_here"
```

---

## Usage Guide

The scripts are designed to be run sequentially from the command line.

### Phase 1: Base Structure
Fetch the most stable phase of your host material.
```bash
python 01_base_structures/01_get_base_structure.py --formula HfO2 --crystal_system cubic
```

### Phase 2: Supercell Creation
Expand the base structure to your desired dimensions.
```bash
python 02_supercell/02_create_supercell.py -i data/01_base_structure/cubic/HfO2_base_cubic_mp-550893.cif -s 3 3 3
```

### Phase 3: SQS Generation
Generate statistically disordered doped structures. Features a configurable soft-stop mechanism.
```bash
python 03_sqs/03_generate_sqs_atat.py -i data/02_supercells/cubic/HfO2_supercell.cif -e Hf -p cubic -t 1800
```

### Phase 4: MLIP Relaxation
Relax the SQS structures using SevenNet.
```bash
python 04_relaxation/04_relax_structures.py -i data/03_sqs_doped_structures/cubic -p cubic
```

### Phase 5: ALIGNN Property Prediction
Extract advanced properties into clean CSV summaries.
```bash
python 05_analysis_alignn/05_predict_properties_alignn.py -i data/04_relaxed_structures/cubic -p cubic -c "model_cache/17005681"
```

---

## 📝 License
This project is open-access and available under the MIT License.
