import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Ensure we can import modules from the current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from get_matrix import get_DFT_Matrix

# Re-implement generate_matrices from core_mrfft_testing_int.py to avoid dependency issues or side effects
def generate_matrices(a, b):
    """
    Generate the first stage a x a DFT matrix and the second stage a matrices of size b x b.
    Same logic as in core_mrfft_testing_int.py.
    """
    # 1. Generate a x a DFT matrix
    re_DFT_a, im_DFT_a, DFT_a = get_DFT_Matrix(a)
    # Clean small values
    DFT_a = np.where(np.abs(DFT_a.real) < 1e-8, 0, DFT_a.real) + 1j * np.where(np.abs(DFT_a.imag) < 1e-8, 0, DFT_a.imag)

    # 2. Generate (ab) x (ab) DFT matrix
    re_DFT_large, im_DFT_large, DFT_large = get_DFT_Matrix(a * b)
    
    # Extract first b columns
    extracted_columns = DFT_large[:, :b]
    extracted_columns = np.where(np.abs(extracted_columns.real) < 1e-8, 0, extracted_columns.real) + 1j * np.where(np.abs(extracted_columns.imag) < 1e-8, 0, extracted_columns.imag)

    y_matrices = []

    # Iterate to get a groups of rows
    for i in range(a):
        # Rows: i, i+a, i+2a, ...
        rows = np.arange(i, a*b, a)
        extracted_rows = extracted_columns[rows, :]
        extracted_rows = np.where(np.abs(extracted_rows.real) < 1e-8, 0, extracted_rows.real) + 1j * np.where(np.abs(extracted_rows.imag) < 1e-8, 0, extracted_rows.imag)
        y_matrices.append(extracted_rows.T) # Note the Transpose .T
    
    return DFT_a, y_matrices

def map_to_differential_pairs(matrix):
    """
    Maps a complex matrix to 4 real matrices representing differential pairs:
    Real Positive (R.P.), Real Negative (R.N.), Imaginary Positive (I.P.), Imaginary Negative (I.N.)
    
    Mapping rule:
    W = G+ - G-
    If W > 0: G+ = W, G- = 0
    If W < 0: G+ = 0, G- = |W|
    """
    re = matrix.real
    im = matrix.imag
    
    rp = np.maximum(re, 0)
    rn = np.maximum(-re, 0)
    ip = np.maximum(im, 0)
    in_ = np.maximum(-im, 0) # in is reserved keyword
    
    return rp, rn, ip, in_

def plot_conductance_map(rp, rn, ip, in_, title, filename):
    """
    Plots the 4 differential pair matrices side-by-side as a conductance map.
    Matches the layout: R.P. | R.N. | I.P. | I.N.
    """
    # Concatenate horizontally
    # To make it look like the user's image g, we can stack them horizontally
    # combined shape: (rows, cols * 4)
    combined = np.hstack((rp, rn, ip, in_))
    
    # Normalize to simulated conductance range (e.g., 0 to 20 uS)
    # Assuming the input matrix values are normalized weights (e.g. -1 to 1)
    # We map 1.0 to 20 uS for visualization
    max_val = np.max(combined) if np.max(combined) > 0 else 1.0
    conductance_map = (combined / max_val) * 20.0 # Scale to 0-20 uS
    
    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(conductance_map, cmap='viridis', aspect='equal')
    
    # Add vertical dashed lines to separate sections
    rows, cols = rp.shape
    for i in range(1, 4):
        ax.axvline(x=cols * i - 0.5, color='white', linestyle='--', linewidth=1)
        
    # Add labels for sections
    section_labels = ["R.P.", "R.N.", "I.P.", "I.N."]
    for i, label in enumerate(section_labels):
        ax.text(cols * i + cols/2, -1, label, ha='center', va='bottom', fontsize=12, fontweight='bold')
        
    ax.axis('off')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
    cbar.set_label('Conductance (µS)', fontsize=10)
    
    plt.title(title, fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved {filename}")

def main():
    # Parameters for 512x512 task
    N_total = 512
    a = 16
    b = 32
    
    print(f"Generating matrices for N={N_total} (a={a}, b={b})...")
    DFT_a, y_matrices = generate_matrices(a, b)
    
    # 1. Visualize the 16x16 DFT matrix (DFT_a)
    print("Processing DFT-16 matrix...")
    rp, rn, ip, in_ = map_to_differential_pairs(DFT_a)
    plot_conductance_map(rp, rn, ip, in_, 
                        f"DFT-{a} Matrix Differential Pair Mapping ({a}x{a})", 
                        "DFT_16_DiffPair_Viz.png")
    
    # 2. Visualize one of the 32x32 rotation matrices (y_matrices[1])
    # The rotation matrices vary slightly by index. Let's pick index 1 (second one).
    print("Processing Rotation Matrix (32x32)...")
    idx = 1
    rot_matrix = y_matrices[idx]
    rp, rn, ip, in_ = map_to_differential_pairs(rot_matrix)
    plot_conductance_map(rp, rn, ip, in_, 
                        f"Rotation Matrix (Index {idx}) Differential Pair Mapping ({b}x{b})", 
                        "Rotation_32_DiffPair_Viz.png")

    # 3. Visualize ALL rotation matrices combined?
    # The user asked about "512*512 reconstruction task... partitioned into 16x16 and 32x32".
    # There are 16 such 32x32 matrices.
    # We could show them all grid-like if needed, but the detailed view above is likely what they want to see the "texture" of.

if __name__ == "__main__":
    main()
