import os
import argparse
from pathlib import Path
from pymatgen.core import Structure

def create_supercell(input_file: str, size: list[int], output_dir: str):
    """
    Reads a base crystal structure and generates a supercell of specified dimensions.
    """
    # 1. Validate input file
    if not os.path.exists(input_file):
        print(f"✗ Error: Base structure not found at:")
        print(f"  {os.path.abspath(input_file)}")
        print("\nPlease provide a valid path to a CIF file using the -i flag.")
        exit(1)

    # 2. Ensure save directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Format the size string for logging (e.g., "3x3x3")
    size_str = "x".join(map(str, size))
    
    print("=" * 80)
    print(f"CREATING {size_str} SUPERCELL")
    print("=" * 80)

    # 3. Load base structure and extract properties
    base_structure = Structure.from_file(input_file)
    formula = base_structure.composition.reduced_formula

    print(f"\nOriginal Structure:")
    print(f"  File: {os.path.basename(input_file)}")
    print(f"  Formula: {formula}")
    
    # Dynamically count atoms of any element type
    comp_dict = base_structure.composition.get_el_amt_dict()
    for element, count in comp_dict.items():
        print(f"  {element} atoms: {int(count)}")
    print(f"  Total atoms: {len(base_structure)}")

    # 4. Create the supercell
    # Pymatgen allows multiplying a structure object by a list of 3 integers
    supercell = base_structure * size
    supercell_formula = supercell.composition.reduced_formula

    print(f"\n{size_str} Supercell:")
    print(f"  Formula: {supercell_formula}")
    
    # Dynamically count atoms in the new supercell
    supercell_comp_dict = supercell.composition.get_el_amt_dict()
    for element, count in supercell_comp_dict.items():
        print(f"  {element} atoms: {int(count)}")
    print(f"  Total atoms: {len(supercell)}")

    # 5. Smart Filename Generation
    # Extracts the original filename (without .cif) and appends the supercell size
    input_path_obj = Path(input_file)
    base_filename = input_path_obj.stem
    supercell_filename = f"{base_filename}_supercell_{size_str}.cif"
    
    save_filepath = os.path.join(output_dir, supercell_filename)
    supercell.to(filename=save_filepath, fmt="cif")

    print(f"\n✓ Supercell saved to:")
    print(f"  {os.path.abspath(save_filepath)}")
    print("\n" + "=" * 80)
    print(f"Next step: Use this file in 03_generate_sqs_doped_structures.py")
    print("=" * 80)

if __name__ == "__main__":
    # 6. Command Line Argument Parsing
    parser = argparse.ArgumentParser(description="Generate a supercell from a base CIF structure.")
    
    # Required input
    parser.add_argument("-i", "--input", type=str, required=True, 
                        help="Path to the input base structure CIF file")
    
    # Optional arguments with defaults
    parser.add_argument("-s", "--size", type=int, nargs=3, default=[3, 3, 3], 
                        help="Supercell dimensions (e.g., 3 3 3). Default is 3 3 3.")
    parser.add_argument("-o", "--output_dir", type=str, default="../../data/02_supercells", 
                        help="Directory to save the generated supercell CIF file")
    
    args = parser.parse_args()
    
    create_supercell(args.input, args.size, args.output_dir)