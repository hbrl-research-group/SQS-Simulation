# High-Throughput SQS Simulation Pipeline

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An automated, high-throughput computational pipeline for generating, relaxing, and evaluating doped materials using Special Quasi-random Structures (SQS) and state-of-the-art Machine Learning Interatomic Potentials (MLIPs). 

Developed by the [Han-Bo-Ram Lee Research Group](https://github.com/hbrl-research-group).

## 🔬 Overview

This repository provides an end-to-end toolkit to scale up materials discovery (originally designed for high-k dielectric HfO₂ doping). It transitions seamlessly from API-driven structural downloads to deep-learning property prediction, bypassing computationally expensive DFT relaxations.

**Core Pipeline:**
1. **Base Generation:** Fetch stable host structures via the Materials Project API.
2. **Expansion:** Generate highly customizable supercells.
3. **SQS Doping:** Implement exact-stoichiometry doping and statistical disorder using ATAT's Monte Carlo SQS (`mcsqs`) algorithm.
4. **Fast Relaxation:** Achieve DFT-level structural relaxations in minutes using the **SevenNet** graph neural network potential.
5. **Property Prediction:** Screen relaxed structures for bandgap, formation energy, dielectric constant, and mechanical moduli using **ALIGNN**.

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