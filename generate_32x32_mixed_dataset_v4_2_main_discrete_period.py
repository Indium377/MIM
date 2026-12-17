"""
32x32 mixed-variable MIM absorber dataset generator
Version: v4.3 MAIN (discrete 0.5-mm period + 0.1-mm substrate thickness grids)

IMPORTANT
---------
1. This script is based on the user's current CST workflow and the supplied v3 draft.
2. CST automation calls and project-specific VBA names must be checked against the installed
   CST version. This script has NOT been executed against the user's local CST installation.
3. Keep RUN_PHASE="validate" first. Do not launch the full campaign until the three validation
   runs have been inspected in CST and the CSV.
4. The 6,712 active-learning runs are deliberately a later phase: they require a trained
   surrogate/ensemble and a candidate file. This script accepts that candidate file in
   RUN_PHASE="active".
"""

import os
import sys
import csv
import json
import time
import gc
import math
import hashlib
import random
import traceback
from pathlib import Path

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation, binary_erosion
from scipy.stats import qmc
from scipy.interpolate import interp1d

# =============================================================================
# 1. USER CONFIGURATION
# =============================================================================

# Confirmed from your P3 folder screenshot. Change only if your installation differs.
CST_PYTHON_LIBRARY = r"C:\CST Simula\CST Program Files\AMD64\python_cst_libraries"
PROJECT_PATH = r"C:\Project\P3\MIM_BASE.cst"
OUTPUT_DIR = r"C:\Project\P3\dataset_output_32x32"
# Run one phase at a time:
#   "validate"     : 3 physical-parameter/CST smoke tests
#   "initial"      : 8,192 Sobol + diverse D4 geometry samples
#   "interaction"  : 4,096 runs; 32 fixed geometries x 128 Sobol parameter sets
#   "active"       : runs candidate rows from ACTIVE_CANDIDATES_CSV
#   "validation"   : creates a separate 1,000-row holdout dataset (not training data)
RUN_PHASE = "initial"

# Continuous physical parameter ranges
P_BOUNDS = (7.0, 12.0)       # unit-cell period, mm
P_STEP_MM = 0.5               # realistic discrete periods: 7.0, 7.5, 8.0, ..., 12.0 mm
P_LEVELS_MM = tuple(round(P_BOUNDS[0] + i * P_STEP_MM, 1)
                    for i in range(int(round((P_BOUNDS[1] - P_BOUNDS[0]) / P_STEP_MM)) + 1))
H_BOUNDS = (0.8, 3.2)         # substrate thickness, mm
H_STEP_MM = 0.1              # practical substrate-thickness resolution: 0.8, 0.9, ... 3.2 mm
EPS_BOUNDS = (2.2, 4.5)       # relative permittivity
TAND_BOUNDS = (0.002, 0.025)  # dielectric loss tangent

# Optional commercial-laminate mode. In this mode eps_r/tan_d are selected together.
MATERIAL_MODE = "continuous"  # "continuous" or "commercial"
COMMERCIAL_SUBSTRATES = [
    {"material_id": "Rogers_RT5880_nominal", "eps_r": 2.20, "tan_d": 0.0009},
    {"material_id": "Rogers_RO3003_nominal", "eps_r": 3.00, "tan_d": 0.0010},
    {"material_id": "Rogers_RO4003C_nominal", "eps_r": 3.55, "tan_d": 0.0027},
    {"material_id": "Rogers_RO4350B_nominal", "eps_r": 3.66, "tan_d": 0.0037},
    {"material_id": "FR4_nominal", "eps_r": 4.40, "tan_d": 0.0200},
]

GRID_N = 32
TCU_MM = 0.035
RECYCLE_EVERY = 30
RANDOM_SEED = 20261116

INITIAL_N = 8192                 # 2^13 Sobol points
INTERACTION_N = 4096             # 32 geometries x 128 physical parameter points
INTERACTION_GEOMETRIES = 32
INTERACTION_PARAMETER_POINTS = 128
ACTIVE_N = 6712
VALIDATION_N = 1000

ACTIVE_CANDIDATES_CSV = os.path.join(OUTPUT_DIR, "active_candidates_for_cst.csv")

# Exact common spectrum grid: 8.000 to 18.000 GHz, inclusive, 1001 points
TARGET_FREQS_GHZ = 8.0 + 10.0 * np.arange(1001, dtype=float) / 1000.0

# Keep the existing base project's boundary/port configuration.
# This script intentionally does NOT rewrite Boundary settings or Floquet ports.
# Only geometry/material/parameter-dependent objects are rebuilt.

os.makedirs(OUTPUT_DIR, exist_ok=True)
sys.path.insert(0, CST_PYTHON_LIBRARY)

try:
    import cst.results
    from cst.interface import DesignEnvironment
except Exception as exc:
    raise RuntimeError(
        "Could not import CST Python API. Check CST_PYTHON_LIBRARY and the Python "
        "environment used to run this script.\n"
        f"Configured library: {CST_PYTHON_LIBRARY}\nOriginal error: {exc}"
    )

# =============================================================================
# 2. FILES / CHECKPOINTS
# =============================================================================

PHASE_FILES = {
    "initial": os.path.join(OUTPUT_DIR, "mim_32x32_initial_sobol_8192.csv"),
    "interaction": os.path.join(OUTPUT_DIR, "mim_32x32_interaction_4096.csv"),
    "active": os.path.join(OUTPUT_DIR, "mim_32x32_active_learning_6712.csv"),
    "validation": os.path.join(OUTPUT_DIR, "mim_32x32_validation_1000.csv"),
    "validate": os.path.join(OUTPUT_DIR, "mim_32x32_validation_smoke.csv"),
}
STATE_FILES = {
    phase: os.path.join(OUTPUT_DIR, f"progress_{phase}.json")
    for phase in PHASE_FILES
}
METADATA_JSON = os.path.join(OUTPUT_DIR, "dataset_metadata_v4.json")


def atomic_json_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_state(phase):
    path = STATE_FILES[phase]
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        if state.get("phase") != phase:
            raise RuntimeError(f"Checkpoint phase mismatch in {path}")
        return state
    return {
        "phase": phase,
        "next_index": 0,
        "saved_count": 0,
        "failed_indices": [],
        "completed": False,
    }


def save_state(phase, state):
    atomic_json_write(STATE_FILES[phase], state)


def write_metadata():
    metadata = {
        "dataset_version": "v4_mixed_variable_32x32",
        "grid_resolution": [GRID_N, GRID_N],
        "symmetry": "D4 for initial/interaction; validation includes OOD asymmetric patterns",
        "independent_D4_pixels": 136,
        "copper_thickness_mm": TCU_MM,
        "parameter_bounds": {
            "P_mm": list(P_BOUNDS),
            "P_allowed_values_mm": list(P_LEVELS_MM),
            "P_step_mm": P_STEP_MM,
            "h_mm": list(H_BOUNDS),
            "h_step_mm": H_STEP_MM,
            "eps_r": list(EPS_BOUNDS),
            "tan_d": list(TAND_BOUNDS),
        },
        "material_mode": MATERIAL_MODE,
        "frequency_grid_GHz": {
            "start": 8.0, "stop": 18.0, "points": 1001, "step": 0.01
        },
        "absorption_definition": "A(f) = 1 - |S11(f)|^2; ground-backed MIM assumption S21 approximately 0",
        "coverage_definition": "percentage of frequency points with S11_dB <= -10 dB",
        "qualification": {
            "X_BAND_WINNER": "X coverage >= 50% AND min S11 in 8-12 GHz <= -15 dB",
            "KU_BAND_WINNER": "Ku coverage >= 50% AND min S11 in 12-18 GHz <= -15 dB",
            "DUAL_BAND_WINNER": "both X and Ku conditions satisfied",
        },
        "sampling_plan": {
            "initial": INITIAL_N,
            "interaction": INTERACTION_N,
            "active_learning_reserved": ACTIVE_N,
            "validation_holdout": VALIDATION_N,
        },
        "notes": [
            "The validation holdout is stored separately and must not be used for training.",
            "The active-learning phase requires externally generated candidate rows.",
            "CST boundary and Floquet port settings are inherited from the base project."
        ],
    }
    atomic_json_write(METADATA_JSON, metadata)


# =============================================================================
# 3. GEOMETRY GENERATION
# =============================================================================

def enforce_d4_symmetry(grid):
    """Reflect a 16x16 independent triangular quadrant into a 32x32 D4 pattern."""
    q = np.asarray(grid[:16, :16], dtype=np.uint8).copy()
    q = np.triu(q) + np.triu(q, 1).T
    upper = np.hstack([q, np.fliplr(q)])
    full = np.vstack([upper, np.flipud(upper)])
    return full.astype(np.uint8)


def geometry_hash(grid):
    packed = np.packbits(np.asarray(grid, dtype=np.uint8).reshape(-1))
    return hashlib.sha256(packed.tobytes()).hexdigest()[:20]


def generate_canonical_geometry(rng):
    """Generate a D4-symmetric canonical resonator from the upper-left quadrant."""
    grid = np.zeros((32, 32), dtype=np.uint8)
    archetype = rng.choice(["rings", "cross", "square_loops", "slotted_patch"])
    yy, xx = np.ogrid[:32, :32]
    dist = np.sqrt((xx - 15.5) ** 2 + (yy - 15.5) ** 2)

    if archetype == "rings":
        ro = int(rng.integers(11, 15))
        ri = int(rng.integers(7, ro - 1))
        grid[(dist <= ro) & (dist >= ri)] = 1
        if rng.random() < 0.65:
            ro2 = int(rng.integers(4, max(5, ri - 1)))
            ri2 = int(rng.integers(2, max(3, ro2 - 1)))
            grid[(dist <= ro2) & (dist >= ri2)] = 1
        if rng.random() < 0.45:
            gap = int(rng.choice([1, 2]))
            grid[16-gap:16+gap, :] = 0
            grid[:, 16-gap:16+gap] = 0

    elif archetype == "cross":
        arm_w = int(rng.choice([2, 4, 6]))
        arm_end = int(rng.integers(4, 8))
        half = arm_w // 2
        grid[16-half:16+half, arm_end:32-arm_end] = 1
        grid[arm_end:32-arm_end, 16-half:16+half] = 1
        cap_t = int(rng.choice([1, 2, 3]))
        cap_span = int(rng.integers(8, 14))
        lo, hi = 16-cap_span, 16+cap_span
        grid[arm_end:arm_end+cap_t, lo:hi] = 1
        grid[32-arm_end-cap_t:32-arm_end, lo:hi] = 1
        grid[lo:hi, arm_end:arm_end+cap_t] = 1
        grid[lo:hi, 32-arm_end-cap_t:32-arm_end] = 1

    elif archetype == "square_loops":
        pad = int(rng.integers(2, 6))
        thick = int(rng.integers(1, 4))
        grid[pad:32-pad, pad:32-pad] = 1
        cut = pad + thick
        grid[cut:32-cut, cut:32-cut] = 0
        if rng.random() < 0.65 and cut + 2 < 14:
            pad2 = int(rng.integers(cut+2, 14))
            thick2 = int(rng.integers(1, 3))
            grid[pad2:32-pad2, pad2:32-pad2] = 1
            cut2 = pad2 + thick2
            if cut2 < 16:
                grid[cut2:32-cut2, cut2:32-cut2] = 0

    else:  # slotted patch
        pad = int(rng.integers(4, 8))
        grid[pad:32-pad, pad:32-pad] = 1
        slot_w = int(rng.choice([1, 2]))
        slot_d = int(rng.integers(4, 9))
        grid[pad:pad+slot_d, 16-slot_w:16+slot_w] = 0
        grid[32-pad-slot_d:32-pad, 16-slot_w:16+slot_w] = 0
        grid[16-slot_w:16+slot_w, pad:pad+slot_d] = 0
        grid[16-slot_w:16+slot_w, 32-pad-slot_d:32-pad] = 0

    # Small controlled perturbation in the independent quadrant, then enforce symmetry.
    q = grid[:16, :16].copy()
    flip_prob = float(rng.uniform(0.005, 0.035))
    flips = (rng.random((16, 16)) < flip_prob).astype(np.uint8)
    q ^= flips
    temp = np.zeros((32, 32), dtype=np.uint8)
    temp[:16, :16] = q
    return enforce_d4_symmetry(temp)


def generate_smooth_geometry(rng):
    noise = rng.normal(size=(16, 16))
    smooth = gaussian_filter(noise, sigma=float(rng.uniform(1.0, 2.4)))
    threshold = float(np.percentile(smooth, rng.uniform(42, 68)))
    q = (smooth > threshold).astype(np.uint8)
    # Remove isolated single-cell dust without forcing every region to connect.
    q = binary_erosion(binary_dilation(q, iterations=1), iterations=1).astype(np.uint8)
    temp = np.zeros((32, 32), dtype=np.uint8)
    temp[:16, :16] = q
    return enforce_d4_symmetry(temp)


def generate_morphological_geometry(rng):
    q = (rng.random((16, 16)) < float(rng.uniform(0.12, 0.30))).astype(np.uint8)
    q = binary_dilation(q, iterations=int(rng.choice([1, 2]))).astype(np.uint8)
    if rng.random() < 0.5:
        q = binary_erosion(q, iterations=1).astype(np.uint8)
    temp = np.zeros((32, 32), dtype=np.uint8)
    temp[:16, :16] = q
    return enforce_d4_symmetry(temp)


def generate_controlled_random_geometry(rng):
    q = np.zeros((16, 16), dtype=np.uint8)
    for r in range(16):
        for c in range(r, 16):
            value = int(rng.random() < float(rng.uniform(0.25, 0.65)))
            q[r, c] = value
            q[c, r] = value
    # Smooth/clean the quadrant to reduce checkerboard-scale fragments.
    q = binary_dilation(q, iterations=1).astype(np.uint8)
    temp = np.zeros((32, 32), dtype=np.uint8)
    temp[:16, :16] = q
    return enforce_d4_symmetry(temp)


def generate_d4_geometry(rng):
    pick = rng.random()
    if pick < 0.35:
        return generate_canonical_geometry(rng)
    if pick < 0.65:
        return generate_smooth_geometry(rng)
    if pick < 0.87:
        return generate_morphological_geometry(rng)
    return generate_controlled_random_geometry(rng)


def generate_asymmetric_ood_geometry(rng):
    """OOD validation only: smooth full-grid patterns without D4 enforcement."""
    noise = rng.normal(size=(32, 32))
    smooth = gaussian_filter(noise, sigma=float(rng.uniform(1.0, 2.5)))
    q = (smooth > np.percentile(smooth, rng.uniform(45, 65))).astype(np.uint8)
    q = binary_dilation(q, iterations=1).astype(np.uint8)
    return q


def merge_pixels_to_rectangles(grid):
    """Greedy exact rectangle decomposition; returned indices use exclusive r1/c1."""
    rows, cols = grid.shape
    visited = np.zeros((rows, cols), dtype=bool)
    rects = []
    for r in range(rows):
        for c in range(cols):
            if grid[r, c] == 0 or visited[r, c]:
                continue
            c1 = c
            while c1 < cols and grid[r, c1] == 1 and not visited[r, c1]:
                c1 += 1
            r1 = r + 1
            while r1 < rows:
                if np.all(grid[r1, c:c1] == 1) and not np.any(visited[r1, c:c1]):
                    r1 += 1
                else:
                    break
            visited[r:r1, c:c1] = True
            rects.append((r, c, r1, c1))
    return rects


# =============================================================================
# 4. PARAMETER SAMPLING AND PHASE PLANS
# =============================================================================

def sobol_parameters(n, seed):
    """Sobol sampling with realistic discrete P and h settings.

    P uses only 0.5-mm steps (7.0, 7.5, ..., 12.0 mm).
    h uses 0.1-mm steps (0.8, 0.9, ..., 3.2 mm).
    eps_r and tan_d remain variable and are rounded to sensible reported precision.
    """
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Sobol batch size must be a power of 2; got {n}")
    sampler = qmc.Sobol(d=4, scramble=True, seed=seed)
    unit = sampler.random_base2(m=int(math.log2(n)))

    p_idx = np.minimum((unit[:, 0] * len(P_LEVELS_MM)).astype(int), len(P_LEVELS_MM) - 1)
    p_values = np.asarray(P_LEVELS_MM, dtype=float)[p_idx]

    h_steps = int(round((H_BOUNDS[1] - H_BOUNDS[0]) / H_STEP_MM))
    h_idx = np.rint(unit[:, 1] * h_steps).astype(int)
    h_values = H_BOUNDS[0] + h_idx * H_STEP_MM
    h_values = np.clip(h_values, H_BOUNDS[0], H_BOUNDS[1])

    eps_values = EPS_BOUNDS[0] + unit[:, 2] * (EPS_BOUNDS[1] - EPS_BOUNDS[0])
    tand_values = TAND_BOUNDS[0] + unit[:, 3] * (TAND_BOUNDS[1] - TAND_BOUNDS[0])

    return np.column_stack((p_values, h_values, eps_values, tand_values))


def apply_material_mode(params, index):
    P, h, eps, tand = [float(x) for x in params]
    if MATERIAL_MODE == "commercial":
        mat = COMMERCIAL_SUBSTRATES[index % len(COMMERCIAL_SUBSTRATES)]
        return P, h, float(mat["eps_r"]), float(mat["tan_d"]), mat["material_id"]
    return P, h, eps, tand, "continuous"


def make_sample(index, grid, params):
    P, h, eps, tand, mat_id = apply_material_mode(params, index)
    # Enforce the same manufacturable parameter grid for every phase.
    P = min(P_LEVELS_MM, key=lambda value: abs(value - P))
    h = H_BOUNDS[0] + round((h - H_BOUNDS[0]) / H_STEP_MM) * H_STEP_MM
    h = min(max(h, H_BOUNDS[0]), H_BOUNDS[1])
    return {
        "sample_index": int(index),
        "geometry_hash": geometry_hash(grid),
        "material_id": mat_id,
        "P_mm": round(float(P), 1),
        "h_mm": round(float(h), 1),
        "eps_r": round(eps, 3),
        "tan_d": round(tand, 5),
        "grid": np.asarray(grid, dtype=np.uint8),
    }


def build_initial_plan():
    params = sobol_parameters(INITIAL_N, RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED + 1)
    plan, seen = [], set()
    for i, p in enumerate(params):
        attempts = 0
        while True:
            grid = generate_d4_geometry(rng)
            gh = geometry_hash(grid)
            if gh not in seen:
                seen.add(gh)
                break
            attempts += 1
            if attempts > 10000:
                raise RuntimeError("Could not generate enough unique geometries.")
        plan.append(make_sample(i, grid, p))
    return plan


def build_interaction_plan():
    """32 fixed D4 topologies, each evaluated at the same 128 Sobol physical settings."""
    if INTERACTION_GEOMETRIES * INTERACTION_PARAMETER_POINTS != INTERACTION_N:
        raise ValueError("Interaction allocation must multiply to INTERACTION_N.")
    rng = np.random.default_rng(RANDOM_SEED + 2)
    geometries = []
    seen = set()
    while len(geometries) < INTERACTION_GEOMETRIES:
        grid = generate_d4_geometry(rng)
        gh = geometry_hash(grid)
        if gh not in seen:
            seen.add(gh)
            geometries.append(grid)
    params = sobol_parameters(INTERACTION_PARAMETER_POINTS, RANDOM_SEED + 3)
    plan = []
    idx = 0
    for g_idx, grid in enumerate(geometries):
        for p_idx, p in enumerate(params):
            sample = make_sample(idx, grid.copy(), p)
            sample["sample_index"] = idx
            sample["interaction_geometry_id"] = f"IG{g_idx:02d}"
            sample["parameter_point_id"] = f"PP{p_idx:03d}"
            plan.append(sample)
            idx += 1
    return plan


def build_smoke_validation_plan():
    configs = [
        (7.5, 1.0, 2.20, 0.0020, "smoke_low"),
        (9.5, 1.8, 3.55, 0.0100, "smoke_mid"),
        (12.0, 3.0, 4.40, 0.0220, "smoke_high"),
    ]
    rng = np.random.default_rng(101)
    plan = []
    for i, (P, h, eps, tand, mat_id) in enumerate(configs):
        grid = generate_canonical_geometry(rng)
        plan.append({
            "sample_index": i, "geometry_hash": geometry_hash(grid),
            "material_id": mat_id, "P_mm": P, "h_mm": h,
            "eps_r": eps, "tan_d": tand, "grid": grid,
        })
    return plan


def build_holdout_plan():
    """Separate 1,000-sample holdout: 500 D4 in-distribution + 500 asymmetric OOD."""
    n_each = VALIDATION_N // 2
    if n_each * 2 != VALIDATION_N:
        raise ValueError("VALIDATION_N must be even.")
    params_id = sobol_parameters(512, RANDOM_SEED + 40)[:n_each]
    params_ood = sobol_parameters(512, RANDOM_SEED + 41)[:n_each]
    rng_id = np.random.default_rng(RANDOM_SEED + 42)
    rng_ood = np.random.default_rng(RANDOM_SEED + 43)
    plan = []
    for i in range(n_each):
        plan.append(make_sample(i, generate_d4_geometry(rng_id), params_id[i]))
        plan[-1]["validation_split"] = "ID"
    for i in range(n_each):
        plan.append(make_sample(n_each + i, generate_asymmetric_ood_geometry(rng_ood), params_ood[i]))
        plan[-1]["validation_split"] = "OOD_asymmetric"
    return plan


def build_active_plan():
    if not os.path.exists(ACTIVE_CANDIDATES_CSV):
        raise FileNotFoundError(
            "Active-learning candidate file not found. Train the surrogate/ensemble first "
            f"and export candidate rows to: {ACTIVE_CANDIDATES_CSV}"
        )
    plan = []
    with open(ACTIVE_CANDIDATES_CSV, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            pixels = np.array([int(float(row[f"pixel_{j}"])) for j in range(1024)], dtype=np.uint8)
            grid = pixels.reshape(32, 32)
            sample = make_sample(
                i, grid,
                [float(row["P_mm"]), float(row["h_mm"]),
                 float(row["eps_r"]), float(row["tan_d"])]
            )
            sample["geometry_hash"] = row.get("geometry_hash") or sample["geometry_hash"]
            sample["material_id"] = row.get("material_id", "active_candidate")
            plan.append(sample)
    if len(plan) > ACTIVE_N:
        plan = plan[:ACTIVE_N]
    return plan


# =============================================================================
# 5. CST VBA GEOMETRY / MATERIAL UPDATE
# =============================================================================

def build_cst_vba(sample):
    P = float(sample["P_mm"])
    h = float(sample["h_mm"])
    eps = float(sample["eps_r"])
    tand = float(sample["tan_d"])
    grid = sample["grid"]

    half_p = P / 2.0
    pixel_w = P / GRID_N
    z_ground_0, z_ground_1 = 0.0, TCU_MM
    z_sub_0, z_sub_1 = TCU_MM, TCU_MM + h
    z_top_0, z_top_1 = z_sub_1, z_sub_1 + TCU_MM

    rectangles = merge_pixels_to_rectangles(grid)
    # Update the existing CST parameter table as well as the explicit geometry.
    # eps_r and tan_d are also used as expressions in CustomDielectric below.
    lines = [
        "Sub Main()",
        f'    StoreParameter "P", "{P:.8f}"',
        f'    StoreParameter "N_pix", "{GRID_N}"',
        f'    StoreParameter "d_pix", "P/N_pix"',
        f'    StoreParameter "t_sub", "{h:.8f}"',
        f'    StoreParameter "eps_r", "{eps:.8f}"',
        f'    StoreParameter "tan_d", "{tand:.8f}"',
        f'    StoreParameter "tcu", "{TCU_MM:.8f}"',
        '    Rebuild',
        '    Dim s As String',
        '    s = ""'
    ]

    def add(cmd):
        safe = cmd.replace('"', '""')
        lines.append(f'    s = s & "{safe}" & vbLf')

    # Delete dynamic components before replacing the material they reference.
    for component in ("TopPixels", "DielectricSubstrate", "GroundPlane"):
        add("On Error Resume Next")
        add(f'Component.Delete "{component}"')
        add("On Error GoTo 0")

    add("On Error Resume Next")
    add('Material.Delete "CustomDielectric"')
    add("On Error GoTo 0")

    add("With Material")
    add("    .Reset")
    add('    .Name "CustomDielectric"')
    add('    .Folder ""')
    add('    .Type "Normal"')
    add('    .Epsilon "eps_r"')
    add('    .Mu "1.0"')
    add('    .TanD "tan_d"')
    add('    .TanDFreq "10.0"')
    add('    .TanDGiven "True"')
    add('    .TanDModel "ConstTanD"')
    add('    .Create')
    add("End With")

    # Ground plane
    add('Component.New "GroundPlane"')
    add("With Brick")
    add("    .Reset")
    add('    .Name "ground_copper"')
    add('    .Component "GroundPlane"')
    add('    .Material "Copper (annealed)"')
    add(f'    .Xrange {-half_p:.8f}, {half_p:.8f}')
    add(f'    .Yrange {-half_p:.8f}, {half_p:.8f}')
    add(f'    .Zrange {z_ground_0:.8f}, {z_ground_1:.8f}')
    add("    .Create")
    add("End With")

    # Substrate
    add('Component.New "DielectricSubstrate"')
    add("With Brick")
    add("    .Reset")
    add('    .Name "substrate_layer"')
    add('    .Component "DielectricSubstrate"')
    add('    .Material "CustomDielectric"')
    add(f'    .Xrange {-half_p:.8f}, {half_p:.8f}')
    add(f'    .Yrange {-half_p:.8f}, {half_p:.8f}')
    add(f'    .Zrange {z_sub_0:.8f}, {z_sub_1:.8f}')
    add("    .Create")
    add("End With")

    # Top copper: merged rectangular pixel blocks.
    add('Component.New "TopPixels"')
    for n, (r0, c0, r1, c1) in enumerate(rectangles):
        xmin = -half_p + c0 * pixel_w
        xmax = -half_p + c1 * pixel_w
        ymin = -half_p + r0 * pixel_w
        ymax = -half_p + r1 * pixel_w
        add("With Brick")
        add("    .Reset")
        add(f'    .Name "rect_{n}"')
        add('    .Component "TopPixels"')
        add('    .Material "Copper (annealed)"')
        add(f'    .Xrange {xmin:.8f}, {xmax:.8f}')
        add(f'    .Yrange {ymin:.8f}, {ymax:.8f}')
        add(f'    .Zrange {z_top_0:.8f}, {z_top_1:.8f}')
        add("    .Create")
        add("End With")

    # Intentionally do not rewrite Boundary or Floquet port settings:
    # inherit the validated periodic boundaries and Floquet ports from MIM_BASE.cst.
    # Keep "Fit unit cell to bounding box" ENABLED in CST: the full-size ground
    # and substrate both span [-P/2, +P/2], so the fitted x/y period tracks P.
    lines.append('    AddToHistory "Update_MIM_32x32_Parametric", s')
    lines.append("    Rebuild")
    lines.append("End Sub")
    return "\n".join(lines), len(rectangles)


# =============================================================================
# 6. SOLVER AND SPECTRUM EXTRACTION
# =============================================================================

def run_solver(project):
    try:
        project.model3d.run_solver()
        return True
    except Exception as exc:
        print(f"[SOLVER ERROR] {exc}")
        return False


def extract_spectrum(project_path):
    """Extract complex S11 and interpolate Re/Im onto the fixed 1001-point grid."""
    time.sleep(1.0)
    result_project = None
    tree = None
    item = None
    try:
        result_project = cst.results.ProjectFile(project_path, allow_interactive=True)
        tree = result_project.get_3d()

        candidate_paths = [
            r"1D Results\S-Parameters\SZmax(1),Zmax(1)",
            r"1D Results\S-Parameters\S1,1",
        ]
        for result_path in candidate_paths:
            try:
                item = tree.get_result_item(result_path)
                if item is not None:
                    break
            except Exception:
                item = None

        if item is None:
            print("[RESULT ERROR] Could not find the configured S11 result-tree item.")
            return None

        f_raw = np.asarray(item.get_xdata(), dtype=float).reshape(-1)
        s_raw = np.asarray(item.get_ydata(), dtype=complex).reshape(-1)
        if len(f_raw) != len(s_raw) or len(f_raw) < 4:
            print("[RESULT ERROR] Invalid or insufficient S11 samples.")
            return None

        # Sort and remove duplicate frequency values.
        order = np.argsort(f_raw)
        f_raw, s_raw = f_raw[order], s_raw[order]
        f_unique, unique_idx = np.unique(f_raw, return_index=True)
        s_unique = s_raw[unique_idx]
        f_raw, s_raw = f_unique, s_unique

        if f_raw[0] > 8.0 + 1e-6 or f_raw[-1] < 18.0 - 1e-6:
            print(f"[FREQUENCY ERROR] CST range is {f_raw[0]:.6f}–{f_raw[-1]:.6f} GHz, expected 8–18 GHz.")
            return None

        # Linear interpolation of complex components is robust and avoids cubic overshoot.
        re_interp = np.interp(TARGET_FREQS_GHZ, f_raw, s_raw.real)
        im_interp = np.interp(TARGET_FREQS_GHZ, f_raw, s_raw.imag)
        s11 = re_interp + 1j * im_interp

        mag = np.maximum(np.abs(s11), 1e-12)
        s11_db = 20.0 * np.log10(mag)
        absorption = np.clip(1.0 - mag**2, 0.0, 1.0)

        x_mask = (TARGET_FREQS_GHZ >= 8.0) & (TARGET_FREQS_GHZ <= 12.0)
        ku_mask = (TARGET_FREQS_GHZ > 12.0) & (TARGET_FREQS_GHZ <= 18.0)

        x_db = s11_db[x_mask]
        ku_db = s11_db[ku_mask]
        cov_x = float(np.mean(x_db <= -10.0) * 100.0)
        cov_ku = float(np.mean(ku_db <= -10.0) * 100.0)
        min_x = float(np.min(x_db))
        min_ku = float(np.min(ku_db))
        min_all = float(np.min(s11_db))

        x_win = cov_x >= 50.0 and min_x <= -15.0
        ku_win = cov_ku >= 50.0 and min_ku <= -15.0
        if x_win and ku_win:
            qualification = "DUAL_BAND_WINNER"
        elif x_win:
            qualification = "X_BAND_WINNER"
        elif ku_win:
            qualification = "KU_BAND_WINNER"
        elif min_all <= -15.0:
            qualification = "DEEP_RESONANCE_NONWINNER"
        else:
            qualification = "BASELINE_NONWINNER"

        return {
            "absorption": absorption,
            "cov_x": cov_x,
            "cov_ku": cov_ku,
            "min_s11_x": min_x,
            "min_s11_ku": min_ku,
            "min_s11_all": min_all,
            "qualification": qualification,
        }

    except Exception as exc:
        print(f"[EXTRACTION ERROR] {exc}")
        traceback.print_exc()
        return None
    finally:
        item = None
        tree = None
        result_project = None
        gc.collect()


# =============================================================================
# 7. CSV OUTPUT
# =============================================================================

def csv_header():
    return (
        ["sample_index", "geometry_hash", "material_id", "P_mm", "h_mm", "eps_r", "tan_d",
         "phase", "validation_split"] +
        [f"pixel_{i}" for i in range(1024)] +
        ["X_Band_Cov_%", "Ku_Band_Cov_%", "Min_S11_X_dB", "Min_S11_Ku_dB",
         "Min_S11_All_dB", "qualification"] +
        [f"abs_{i}" for i in range(1001)]
    )


def append_result(csv_path, sample, result, phase):
    new_file = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    validation_split = sample.get("validation_split", "")
    row = (
        [sample["sample_index"], sample["geometry_hash"], sample["material_id"],
         sample["P_mm"], sample["h_mm"], sample["eps_r"], sample["tan_d"],
         phase, validation_split] +
        sample["grid"].reshape(-1).astype(int).tolist() +
        [round(result["cov_x"], 4), round(result["cov_ku"], 4),
         round(result["min_s11_x"], 4), round(result["min_s11_ku"], 4),
         round(result["min_s11_all"], 4), result["qualification"]] +
        np.round(result["absorption"], 7).tolist()
    )
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(csv_header())
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


# =============================================================================
# 8. RUNNER
# =============================================================================

def get_plan(phase):
    if phase == "validate":
        return build_smoke_validation_plan()
    if phase == "initial":
        return build_initial_plan()
    if phase == "interaction":
        return build_interaction_plan()
    if phase == "active":
        return build_active_plan()
    if phase == "validation":
        return build_holdout_plan()
    raise ValueError(f"Unknown RUN_PHASE: {phase}")


def main():
    if not os.path.isfile(PROJECT_PATH):
        raise FileNotFoundError(
            f"CST project not found: {PROJECT_PATH}\n"
            "Update PROJECT_PATH to the actual MIM_BASE.cst location."
        )
    if not os.path.isdir(CST_PYTHON_LIBRARY):
        raise FileNotFoundError(f"CST Python library directory not found: {CST_PYTHON_LIBRARY}")

    write_metadata()
    phase = RUN_PHASE
    plan = get_plan(phase)
    csv_path = PHASE_FILES[phase]
    state = load_state(phase)

    if state.get("completed"):
        print(f"[INFO] Phase '{phase}' is already marked completed in its checkpoint.")
        print("If you intentionally want to rerun it, archive/delete its CSV and progress JSON first.")
        return

    # Guard against silently appending to an unrelated file.
    if state["next_index"] == 0 and os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        raise RuntimeError(
            f"Output CSV already exists but checkpoint starts at zero:\n{csv_path}\n"
            "Archive the old output and matching progress JSON, or restore the matching checkpoint."
        )

    idx = int(state["next_index"])
    if idx < 0 or idx > len(plan):
        raise RuntimeError(f"Invalid checkpoint next_index={idx} for plan length={len(plan)}")

    print(f"[START] Phase={phase} | planned={len(plan)} | resume_index={idx}")
    print(f"[CST] Project={PROJECT_PATH}")
    print(f"[OUTPUT] {csv_path}")

    while idx < len(plan):
        print(f"\n[SESSION] Opening CST session at plan index {idx}")
        cst_env = None
        project = None
        try:
            cst_env = DesignEnvironment()
            project = cst_env.open_project(PROJECT_PATH)

            session_runs = 0
            while session_runs < RECYCLE_EVERY and idx < len(plan):
                sample = plan[idx]
                session_runs += 1
                print("\n" + "-" * 72)
                print(f"Phase {phase} | Sample {idx+1}/{len(plan)} | Saved={state['saved_count']}")
                print(f"P={sample['P_mm']:.1f} mm | h={sample['h_mm']:.1f} mm | "
                      f"eps_r={sample['eps_r']:.3f} | tan_d={sample['tan_d']:.5f}")
                print(f"Material={sample['material_id']} | hash={sample['geometry_hash']} | "
                      f"copper_pixels={int(sample['grid'].sum())}")
                print("-" * 72)

                try:
                    vba, brick_count = build_cst_vba(sample)
                    print(f"[GEOMETRY] Merged top-copper bricks: {brick_count}")
                    project.model3d._execute_vba_code(vba)
                except Exception as exc:
                    print(f"[VBA/GEOMETRY FAILURE] {exc}")
                    traceback.print_exc()
                    state["failed_indices"].append(idx)
                    idx += 1
                    state["next_index"] = idx
                    save_state(phase, state)
                    continue

                if not run_solver(project):
                    state["failed_indices"].append(idx)
                    idx += 1
                    state["next_index"] = idx
                    save_state(phase, state)
                    continue

                result = extract_spectrum(PROJECT_PATH)
                if result is None:
                    state["failed_indices"].append(idx)
                else:
                    append_result(csv_path, sample, result, phase)
                    state["saved_count"] += 1
                    print(f"[SAVED] {result['qualification']} | "
                          f"Xcov={result['cov_x']:.2f}% | Kucov={result['cov_ku']:.2f}% | "
                          f"minS11={result['min_s11_all']:.2f} dB")

                idx += 1
                state["next_index"] = idx
                save_state(phase, state)

        except KeyboardInterrupt:
            print("\n[PAUSED] Keyboard interrupt received; latest checkpoint is saved.")
            state["next_index"] = idx
            save_state(phase, state)
            break
        except Exception as exc:
            print(f"[SESSION ERROR] {exc}")
            traceback.print_exc()
            state["next_index"] = idx
            save_state(phase, state)
            raise
        finally:
            try:
                if project is not None:
                    project.close()
            except Exception:
                pass
            try:
                if cst_env is not None:
                    cst_env.close()
            except Exception:
                pass
            project = None
            cst_env = None
            gc.collect()
            time.sleep(2.0)

    if idx >= len(plan):
        state["completed"] = True
        state["next_index"] = len(plan)
        save_state(phase, state)
        print("\n" + "=" * 72)
        print(f"[COMPLETE] Phase={phase}")
        print(f"Planned={len(plan)} | Saved={state['saved_count']} | Failed={len(state['failed_indices'])}")
        print(f"CSV={csv_path}")
        print("=" * 72)


if __name__ == "__main__":
    main()
