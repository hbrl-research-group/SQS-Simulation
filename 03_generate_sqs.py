#!/usr/bin/env python
"""
SQS Generation - ATAT Direct Subprocess Implementation
Includes Soft Stop and specific bestsqs1.out parsing.
"""

import os
import time
import argparse
import subprocess
import tempfile
import numpy as np
from pathlib import Path
from pymatgen.core import Structure

def write_rndstr_in(structure, host_indices, host_element, dopant, n_dopant, filename):
    """
    Manually writes the rndstr.in file required by ATAT's mcsqs algorithm,
    assigning fractional occupancies to the target host sites.
    """
    lattice = structure.lattice
    x_dopant = n_dopant / len(host_indices)
    x_host = 1.0 - x_dopant
    
    with open(filename, 'w') as f:
        # Write lattice parameters
        a, b, c = lattice.abc
        alpha, beta, gamma = lattice.angles
        f.write(f"{a:.6f} {b:.6f} {c:.6f} {alpha:.6f} {beta:.6f} {gamma:.6f}\n")
        
        # Write lattice vectors (normalized as per ATAT standard)
        f.write("1.0 0.0 0.0\n0.0 1.0 0.0\n0.0 0.0 1.0\n")
        
        # Write atomic positions and occupancies
        for i, site in enumerate(structure):
            x, y, z = site.frac_coords
            if i in host_indices:
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {host_element}={x_host:.10f},{dopant}={x_dopant:.10f}\n")
            else:
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {site.species_string}\n")

def generate_sqs_atat(input_file: str, host_element: str, dopants: list[str], 
                      conc_min: int, conc_max: int, conc_step: int, 
                      output_dir: str, phase_name: str, time_limit: int):
    
    print("=" * 80)
    print(f"SQS GENERATION (ATAT DIRECT) - {phase_name.upper()} PHASE")
    print(f"Target Host: {host_element}")
    print(f"Soft Stop Mode: {time_limit // 60} minutes limit per structure")
    print("=" * 80)

    # 1. Validate Input
    if not os.path.exists(input_file):
        print(f"✗ Error: Base structure not found at:\n  {os.path.abspath(input_file)}")
        exit(1)

    # Check if mcsqs is installed and in PATH
    try:
        subprocess.run(["mcsqs"], capture_output=True)
    except FileNotFoundError:
        print("✗ Error: 'mcsqs' command not found. Ensure ATAT is installed and in your PATH.")
        exit(1)

    base_structure = Structure.from_file(input_file)
    formula = base_structure.composition.reduced_formula
    
    host_sites = [i for i, site in enumerate(base_structure) if site.species_string == host_element]
    total_host = len(host_sites)
    total_atoms = len(base_structure)

    if total_host == 0:
        print(f"✗ Error: No {host_element} atoms found to replace!")
        exit(1)

    print(f"\nLoaded: {formula}")
    print(f"{host_element} atoms: {total_host}")
    print(f"Total atoms: {total_atoms}\n")

    concentrations = np.arange(conc_min, conc_max + 1, conc_step)
    total_gen = 0
    failed_count = 0
    start_time = time.time()
    total_expected = len(dopants) * len(concentrations)

    # 2. Main Processing Loop
    for dopant in dopants:
        print(f"\n{'=' * 80}")
        print(f"DOPANT: {dopant}")
        print(f"{'=' * 80}")
        
        dopant_path = os.path.join(output_dir, dopant)
        os.makedirs(dopant_path, exist_ok=True)
        
        for conc_pct in concentrations:
            n_dopant = int(np.round(total_host * conc_pct / 100.0))
            n_host = total_host - n_dopant
            
            if n_dopant == 0:
                continue

            print(f"  {conc_pct:2d}% ({n_dopant:2d} {dopant}, {n_host:2d} {host_element})...", end=" ", flush=True)
            
            filename = f"{formula}_sqs_{phase_name}_{dopant}_{conc_pct}pct_n{n_dopant}.cif"
            filepath = os.path.join(dopant_path, filename)
            
            if os.path.exists(filepath):
                print("✓ exists")
                total_gen += 1
                continue
            
            try:
                # 3. ATAT Execution in Temporary Directory
                with tempfile.TemporaryDirectory() as tmpdir:
                    rndstr_file = os.path.join(tmpdir, "rndstr.in")
                    write_rndstr_in(base_structure, host_sites, host_element, dopant, n_dopant, rndstr_file)
                    
                    struct_start = time.time()
                    
                    # Generate Clusters
                    p1 = subprocess.run(
                        ["mcsqs", "-2=6", "-3=4"],
                        cwd=tmpdir, capture_output=True, text=True, timeout=180
                    )
                    
                    if p1.returncode != 0:
                        print("✗ cluster generation failed")
                        failed_count += 1
                        continue
                    
                    # Run Monte Carlo SQS Search
                    with open(os.path.join(tmpdir, "mcsqs.log"), "w") as log:
                        process = subprocess.Popen(
                            ["mcsqs", f"-n={total_atoms}", "-ip=1", "-wr=1"],
                            cwd=tmpdir, stdout=log, stderr=log
                        )
                        
                        waited = 0
                        step = 10
                        converged = False
                        
                        # Soft-stop monitoring loop
                        while waited < time_limit:
                            if process.poll() is not None:
                                converged = True
                                break
                            time.sleep(step)
                            waited += step
                        
                        if not converged:
                            # Trigger ATAT's soft stop
                            with open(os.path.join(tmpdir, "stopsqs"), "w") as f:
                                f.write("")
                            try:
                                process.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                process.kill()
                    
                    struct_time = (time.time() - struct_start) / 60
                    
                    # 4. Extract specific bestsqs1.out target
                    bestsqs_file = os.path.join(tmpdir, "bestsqs1.out")
                    if os.path.exists(bestsqs_file):
                        # Pymatgen can parse ATAT .out files directly via Structure.from_file
                        sqs_struct = Structure.from_file(bestsqs_file)
                        sqs_struct.to(filename=filepath, fmt="cif")
                        
                        status = "converged" if converged else "soft-stop"
                        print(f"✓ {status} ({struct_time:.1f}min)")
                        total_gen += 1
                    else:
                        print("✗ no output (bestsqs1.out not generated)")
                        failed_count += 1
            
            except Exception as e:
                print(f"✗ Failed: {str(e)[:40]}")
                failed_count += 1

    # 5. Summary
    elapsed = (time.time() - start_time) / 3600
    print(f"\n{'=' * 80}")
    print(f"SQS GENERATION COMPLETE")
    print(f"{'=' * 80}")
    print(f"Generated: {total_gen} / {total_expected} structures")
    print(f"Failed: {failed_count}")
    print(f"Time: {elapsed:.2f} hours")
    print(f"Location: {os.path.abspath(output_dir)}")
    print("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Direct ATAT mcsqs execution for SQS generation.")
    
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to base supercell CIF")
    parser.add_argument("-e", "--host_element", type=str, default="Hf", help="Element to substitute")
    parser.add_argument("-p", "--phase", type=str, default="orthorhombic", help="Phase string for naming")
    parser.add_argument("-o", "--output_dir", type=str, default="data/03_sqs", help="Output directory")
    
    parser.add_argument("-d", "--dopants", type=str, nargs="+", default=["Y", "La", "Ti", "Ce", "Si", "Al"])
    parser.add_argument("--cmin", type=int, default=2, help="Min concentration %")
    parser.add_argument("--cmax", type=int, default=20, help="Max concentration %")
    parser.add_argument("--cstep", type=int, default=2, help="Concentration step %")
    
    parser.add_argument("-t", "--time", type=int, default=1800, help="Time limit per structure in seconds (default: 1800)")
    
    args = parser.parse_args()
    
    generate_sqs_atat(args.input, args.host_element, args.dopants, 
                      args.cmin, args.cmax, args.cstep, 
                      args.output_dir, args.phase, args.time)