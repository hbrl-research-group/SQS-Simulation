#!/usr/bin/env python
"""
ALIGNN Property Prediction for Relaxed Structures
Advanced properties: MBJ Bandgap, Formation Energy, Dielectric, Bulk/Shear Modulus
"""

import os
import sys
import re
import json
import argparse
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path

# ASE and JARVIS imports
from ase.io import read as ase_read
from jarvis.core.atoms import Atoms
from jarvis.core.graphs import Graph

# ALIGNN imports
try:
    from alignn.models.alignn import ALIGNN, ALIGNNConfig
except ImportError:
    print("✗ Error: ALIGNN is not installed. Please install it in your environment.")
    sys.exit(1)

# =============================================================================
# MODELS CONFIGURATION
# =============================================================================
MODELS_TO_LOAD = {
    "jv_mbj_bandgap_alignn": "bandgap_mbj_eV",           # Accurate bandgap
    "jv_optb88vdw_bandgap_alignn": "bandgap_optb88vdw_eV",  # Standard DFT bandgap
    "jv_formation_energy_peratom_alignn": "formation_energy_eV_per_atom", # Stability
    "jv_epsx_alignn": "dielectric_electronic",           # Electronic dielectric (ε∞)
    "jv_bulk_modulus_kv_alignn": "bulk_modulus_GPa",     # Mechanical stability
    "jv_shear_modulus_kv_alignn": "shear_modulus_GPa"    # Shear modulus
}

def ase_to_jarvis(ase_atoms):
    """Convert ASE atoms to JARVIS Atoms object"""
    lattice_mat = ase_atoms.get_cell().array
    elements = ase_atoms.get_chemical_symbols()
    cart_coords = ase_atoms.get_positions()
    lattice_inv = np.linalg.inv(lattice_mat)
    frac_coords = np.dot(cart_coords, lattice_inv)
    frac_coords = frac_coords - np.floor(frac_coords)
    
    try:
        return Atoms(lattice_mat=lattice_mat, coords=frac_coords, 
                    elements=elements, cartesian=False)
    except TypeError:
        return Atoms(lattice_mat=lattice_mat, coords=frac_coords, 
                    elements=elements)

def load_from_model_cache(model_name, cache_dir, device):
    """Load model from local cache directory"""
    checkpoint_path = cache_dir / model_name / "checkpoint_300.pt"
    config_path = cache_dir / model_name / "config.json"
    
    if not checkpoint_path.exists():
        return None
    
    try:
        with open(config_path, 'r') as f:
            cfg = json.load(f)
        if 'model' in cfg:
            cfg = cfg['model']
        
        try:
            valid_keys = ALIGNNConfig.model_fields.keys() # Pydantic v2
        except:
            valid_keys = ALIGNNConfig.__fields__.keys()   # Pydantic v1
        
        clean_cfg = {k: v for k, v in cfg.items() if k in valid_keys}
        
        model = ALIGNN(ALIGNNConfig(**clean_cfg))
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        model.eval()
        
        return model
    except Exception as e:
        print(f"\n  [Error loading {model_name}: {e}]")
        return None

def extract_info_from_filename(filename, phase_name):
    """
    Dynamically extracts dopant and concentration from the standard filename.
    Expected format: Base_relaxed_phase_Dopant_XXpct_...cif
    """
    dopant, conc_pct = "unknown", 0.0
    # Regex looks for: _(1 or 2 letters)_(\d+)pct
    match = re.search(r'_([A-Za-z]{1,2})_(\d+)pct', filename)
    if match:
        dopant = match.group(1)
        conc_pct = float(match.group(2))
    return dopant, conc_pct

def run_predictions(input_dir, output_dir, model_cache, phase_name):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    cache_path = Path(model_cache)
    
    output_path.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 80)
    print(f"ALIGNN PROPERTY PREDICTION - {phase_name.upper()} PHASE")
    print("Advanced Multi-Property Analysis")
    print(f"Device: {device}")
    print("=" * 80)

    # 1. Load Models
    print("\n>>> LOADING MODELS")
    loaded_models = {}
    for model_name in MODELS_TO_LOAD.keys():
        print(f"Loading {model_name}...", end=" ")
        model = load_from_model_cache(model_name, cache_path, device)
        if model:
            loaded_models[model_name] = model
            print("✓ Loaded")
        else:
            print("⚠️  Not found (will skip)")

    if not loaded_models:
        print("\n✗ Error: No models loaded! Check your --model_cache directory.")
        sys.exit(1)

    print(f"\nLoaded {len(loaded_models)}/{len(MODELS_TO_LOAD)} models.")

    # 2. Scan Directory
    print(f"\n>>> SCANNING INPUT DIRECTORY: {input_path}")
    all_files = sorted(input_path.rglob("*.cif"))
    print(f"Found {len(all_files)} CIF files.\n")

    if not all_files:
        print(f"✗ Error: No CIF files found in {input_path}")
        sys.exit(1)

    results = []
    success_count = 0

    # 3. Main Prediction Loop
    print(">>> RUNNING PREDICTIONS\n")
    for file_path in tqdm(all_files, desc="Processing"):
        fname = file_path.name
        
        try:
            # Prepare Graph
            ase_atoms = ase_read(str(file_path))
            atoms_jarvis = ase_to_jarvis(ase_atoms)
            
            g, lg = Graph.atom_dgl_multigraph(atoms_jarvis)
            lat = torch.tensor(atoms_jarvis.lattice_mat, dtype=torch.float32).unsqueeze(0).to(device)
            model_input = (g.to(device), lg.to(device), lat)
            
            # Parse Metadata
            dopant, conc_pct = extract_info_from_filename(fname, phase_name)
            
            row = {
                "filename": fname,
                "dopant": dopant,
                "concentration_pct": conc_pct,
                "num_atoms": len(atoms_jarvis.elements),
                "filepath": str(file_path)
            }
            
            # Predict
            with torch.no_grad():
                for model_name, prop_name in MODELS_TO_LOAD.items():
                    if model_name in loaded_models:
                        val = loaded_models[model_name](model_input).item()
                        
                        # Handle physical limits (cannot have negative bandgap/modulus)
                        if any(x in prop_name for x in ["bandgap", "modulus", "dielectric"]):
                            val = abs(val)
                        
                        row[prop_name] = float(val)
            
            # Derived properties
            if "dielectric_electronic" in row:
                row["refractive_index"] = float(np.sqrt(row["dielectric_electronic"]))
            
            results.append(row)
            success_count += 1
                
        except Exception as e:
            tqdm.write(f"✗ Error on {fname}: {str(e)[:60]}")

    # 4. Save and Summarize Results
    print("\n" + "=" * 80)
    print("PREDICTION COMPLETE")
    print("=" * 80)

    if results:
        df = pd.DataFrame(results)
        df = df.sort_values(['dopant', 'concentration_pct']).reset_index(drop=True)
        
        main_csv = output_path / f"alignn_predictions_{phase_name}_advanced.csv"
        df.to_csv(main_csv, index=False)
        print(f"✓ Master results saved: {main_csv}")
        
        for dopant in sorted(df['dopant'].unique()):
            if dopant != 'unknown':
                dopant_df = df[df['dopant'] == dopant]
                dopant_csv = output_path / f"alignn_{phase_name}_advanced_{dopant}.csv"
                dopant_df.to_csv(dopant_csv, index=False)
        
        print(f"✓ Success: {success_count}/{len(all_files)}")
        
        # Display Stats
        print("\n>>> DETAILED STATISTICS BY DOPANT\n")
        for dopant in sorted(df['dopant'].unique()):
            if dopant != 'unknown':
                dopant_df = df[df['dopant'] == dopant]
                print(f"\n{dopant}-doped ({phase_name.capitalize()}):")
                print("-" * 60)
                
                if 'bandgap_mbj_eV' in dopant_df.columns:
                    bg = dopant_df['bandgap_mbj_eV'].dropna()
                    if len(bg) > 0: print(f"  Bandgap (MBJ):         {bg.mean():.2f} ± {bg.std():.2f} eV")
                
                if 'formation_energy_eV_per_atom' in dopant_df.columns:
                    fe = dopant_df['formation_energy_eV_per_atom'].dropna()
                    if len(fe) > 0: print(f"  Formation Energy:      {fe.mean():.2f} ± {fe.std():.2f} eV/atom")
                
                if 'refractive_index' in dopant_df.columns:
                    n = dopant_df['refractive_index'].dropna()
                    if len(n) > 0: print(f"  Refractive Index (n):  {n.mean():.2f} ± {n.std():.2f}")
                
                if 'bulk_modulus_GPa' in dopant_df.columns:
                    bm = dopant_df['bulk_modulus_GPa'].dropna()
                    if len(bm) > 0: print(f"  Bulk Modulus:          {bm.mean():.1f} ± {bm.std():.1f} GPa")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ALIGNN property predictions on relaxed CIFs.")
    
    parser.add_argument("-i", "--input", type=str, required=True, help="Directory containing relaxed CIF files")
    parser.add_argument("-o", "--output", type=str, default="data/05_alignn_predictions", help="Output directory for CSV results")
    parser.add_argument("-c", "--model_cache", type=str, default="model_cache/17005681", help="Path to ALIGNN downloaded models")
    parser.add_argument("-p", "--phase", type=str, default="cubic", help="Phase name for organizing outputs")
    
    args = parser.parse_args()
    
    run_predictions(args.input, args.output, args.model_cache, args.phase)