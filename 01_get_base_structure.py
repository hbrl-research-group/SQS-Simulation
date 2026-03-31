import os
import argparse
import sys
from mp_api.client import MPRester
from pymatgen.core import Structure

def fetch_base_structure(formula: str, crystal_system: str, output_dir: str):
    """
    Fetches the most stable base structure for a given formula and crystal system 
    from the Materials Project database.
    """
    # 1. Securely load the API key from environment variables
    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        print("✗ Error: MP_API_KEY environment variable is not set.")
        print("Please set it using: export MP_API_KEY='your_api_key_here'")
        sys.exit(1)

    # 2. Setup dynamic save paths
    phase_specific_path = os.path.join(output_dir, crystal_system)
    os.makedirs(phase_specific_path, exist_ok=True)

    print("=" * 80)
    print(f"FETCHING BASE STRUCTURE - MATERIALS PROJECT")
    print("=" * 80)
    print(f"Formula: {formula}")
    print(f"Crystal System: {crystal_system}")
    print(f"Connecting to Materials Project...\n")

    with MPRester(api_key) as mpr:
        # Query for stable structures
        entries = mpr.materials.summary.search(
            formula=formula,
            crystal_system=crystal_system,
            fields=["structure", "material_id", "energy_above_hull", "symmetry"],
            energy_above_hull=(0, 0.05)
        )

        if not entries:
            print(f"⚠️  Warning: No {crystal_system} {formula} found with strict stability filtering (e_above_hull <= 0.05).")
            print("Searching all entries regardless of stability...\n")
            
            entries = mpr.materials.summary.search(
                formula=formula,
                crystal_system=crystal_system,
                fields=["structure", "material_id", "energy_above_hull", "symmetry"]
            )

        if not entries:
            print(f"✗ Error: No {crystal_system} {formula} found in Materials Project!")
            print("Possible solutions:")
            print("  1. Check if the formula is correct.")
            print("  2. Try querying all phases by omitting the crystal_system filter.")
            sys.exit(1)
        
        print(f"Found {len(entries)} matching entries.\n")
        
        # Display available structures
        print("Available structures:")
        print("-" * 80)
        for i, entry in enumerate(entries):
            print(f"  {i+1}. {entry.material_id}")
            if entry.symmetry:
                print(f"     Space Group: {entry.symmetry.number} ({entry.symmetry.symbol})")
            print(f"     Energy above hull: {entry.energy_above_hull:.4f} eV/atom\n")
        
        # Select the most stable entry
        most_stable_entry = sorted(entries, key=lambda x: x.energy_above_hull)[0]
        structure: Structure = most_stable_entry.structure
        mp_id = most_stable_entry.material_id
        e_above_hull = most_stable_entry.energy_above_hull
        symmetry = most_stable_entry.symmetry

        print("=" * 80)
        print(f"SELECTED: {mp_id}")
        print("=" * 80)
        if symmetry:
            print(f"Space Group: {symmetry.number} ({symmetry.symbol})")
        print(f"Crystal System: {crystal_system}")
        print(f"Energy above hull: {e_above_hull:.4f} eV/atom")
        print(f"Reduced formula: {structure.composition.reduced_formula}")
        print(f"Number of atoms: {len(structure)}\n")

        # Create dynamic filename and save
        filename = f"{formula}_base_{crystal_system}_{mp_id}.cif"
        save_file_path = os.path.join(phase_specific_path, filename)

        structure.to(filename=save_file_path, fmt="cif")
        
        print(f"✓ Successfully saved base structure to:")
        print(f"  {os.path.abspath(save_file_path)}")
        print("=" * 80)

if __name__ == "__main__":
    # 3. Command Line Argument Parsing
    parser = argparse.ArgumentParser(description="Fetch a base crystal structure from the Materials Project.")
    parser.add_argument("-f", "--formula", type=str, required=True, help="Chemical formula (e.g., HfO2)")
    parser.add_argument("-c", "--crystal_system", type=str, required=True, help="Crystal system (e.g., cubic, monoclinic)")
    parser.add_argument("-o", "--output_dir", type=str, default="../../data/01_base_structure", help="Base directory to save the CIF file")
    
    args = parser.parse_args()
    
    fetch_base_structure(args.formula, args.crystal_system, args.output_dir)