#!/usr/bin/env python
"""
High-Accuracy Relaxation of SQS Structures using SevenNet MLIP
"""

import os
import time
import glob
import argparse
import numpy as np

from ase.io import read, write
from ase.optimize import FIRE
from ase.constraints import ExpCellFilter

# Import SevenNet Calculator
from sevenn.calculator import SevenNetCalculator

def relax_structures(input_dir: str, output_dir: str, phase_name: str, 
                     dopants: list[str], cmin: int, cmax: int, cstep: int, 
                     model_name: str, max_force: float, max_steps: int):
    
    print("=" * 80)
    print(f"HIGH-ACCURACY RELAXATION - {model_name} - {phase_name.upper()} PHASE")
    print("=" * 80)
    print(f"Target force convergence: {max_force} eV/Å")
    print(f"Max optimization steps:   {max_steps}")

    os.makedirs(output_dir, exist_ok=True)

    # 1. Load the Machine Learning Interatomic Potential (MLIP)
    print(f"\nLoading {model_name} model...")
    try:
        # Note: modal="mpa" is kept as requested for the ompa model
        calculator = SevenNetCalculator(model_name, modal="mpa")
        print(f"✓ {model_name} loaded successfully!\n")
    except Exception as e:
        print(f"✗ Error loading SevenNet model: {e}")
        exit(1)

    concentrations = np.arange(cmin, cmax + 1, cstep)
    total_structures = 0
    relaxed_count = 0
    failed_count = 0
    start_time = time.time()

    # 2. Main Relaxation Loop
    for dopant in dopants:
        print(f"\n{'=' * 80}")
        print(f"DOPANT: {dopant}")
        print(f"{'=' * 80}")
        
        in_dopant_path = os.path.join(input_dir, dopant)
        if not os.path.exists(in_dopant_path):
            print(f"⚠️  Path not found: {in_dopant_path}")
            failed_count += len(concentrations)
            continue
        
        out_dopant_path = os.path.join(output_dir, dopant)
        os.makedirs(out_dopant_path, exist_ok=True)
        
        for conc_pct in concentrations:
            # 3. Dynamic File Finding (No need to hardcode total host atoms)
            search_pattern = os.path.join(in_dopant_path, f"*_{phase_name}_{dopant}_{conc_pct}pct_*.cif")
            matching_files = glob.glob(search_pattern)
            
            if not matching_files:
                print(f"  {conc_pct:2d}% - ✗ missing input")
                failed_count += 1
                total_structures += 1
                continue
                
            in_path = matching_files[0] # Grab the matched file
            in_filename = os.path.basename(in_path)
            
            # Create corresponding output filename
            out_filename = in_filename.replace("sqs", "relaxed")
            out_path = os.path.join(out_dopant_path, out_filename)
            
            if os.path.exists(out_path):
                print(f"  {conc_pct:2d}% - ✓ already relaxed")
                relaxed_count += 1
                total_structures += 1
                continue
            
            try:
                print(f"  {conc_pct:2d}% ({in_filename})... ", end="", flush=True)
                struct_t0 = time.time()
                
                # 4. ASE Relaxation Process
                atoms = read(in_path)
                atoms.calc = calculator
                
                # Allow volume/cell shape to relax alongside atomic positions
                ecf = ExpCellFilter(atoms, hydrostatic_strain=False)
                
                # FIRE optimizer is highly stable for MLIP relaxations
                opt = FIRE(ecf, dt=0.1, logfile=None)
                opt.run(fmax=max_force, steps=max_steps)
                
                # Save the relaxed structure
                write(out_path, atoms, format="cif")
                
                # Extract final metrics
                forces = atoms.get_forces()
                max_f = float(np.max(np.linalg.norm(forces, axis=1)))
                minutes = (time.time() - struct_t0) / 60.0
                
                print(f"✓ (max|F|={max_f:.3f} eV/Å, {minutes:.1f} min)")
                relaxed_count += 1
            
            except Exception as e:
                print(f"✗ failed: {str(e)[:60]}")
                failed_count += 1
            
            finally:
                total_structures += 1

    # 5. Summary
    elapsed_hours = (time.time() - start_time) / 3600.0

    print(f"\n{'=' * 80}")
    print(f"RELAXATION COMPLETE - {phase_name.upper()} PHASE")
    print(f"{'=' * 80}")
    print(f"Total: {total_structures}")
    print(f"Relaxed: {relaxed_count}")
    print(f"Failed: {failed_count}")
    print(f"Time: {elapsed_hours:.2f} hours")
    print(f"Output: {os.path.abspath(output_dir)}")
    print("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Relax SQS structures using SevenNet.")
    
    # Core paths
    parser.add_argument("-i", "--input", type=str, required=True, help="Input directory containing SQS structures")
    parser.add_argument("-o", "--output", type=str, default="data/04_relaxed_structures", help="Output directory")
    parser.add_argument("-p", "--phase", type=str, default="cubic", help="Phase string for file matching")
    
    # Model parameters
    parser.add_argument("-m", "--model", type=str, default="SevenNet-MF-ompa", help="SevenNet model name or path")
    parser.add_argument("--fmax", type=float, default=0.01, help="Force convergence criteria in eV/A (default: 0.01)")
    parser.add_argument("--steps", type=int, default=1000, help="Maximum optimization steps (default: 1000)")
    
    # Dopant list
    parser.add_argument("-d", "--dopants", type=str, nargs="+", default=["Y", "La", "Ti", "Ce", "Si", "Al"])
    parser.add_argument("--cmin", type=int, default=2, help="Min concentration %")
    parser.add_argument("--cmax", type=int, default=20, help="Max concentration %")
    parser.add_argument("--cstep", type=int, default=2, help="Concentration step %")
    
    args = parser.parse_args()
    
    relax_structures(args.input, args.output, args.phase, args.dopants, 
                     args.cmin, args.cmax, args.cstep, 
                     args.model, args.fmax, args.steps)