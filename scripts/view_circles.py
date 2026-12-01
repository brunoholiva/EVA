"""CLI script to inspect and export representative molecules from #Circles(0.75)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eva.chemistry import morgan_generator  # noqa: E402

CHEMOTYPE_PATTERNS = [
    ("Carboxylic Acid", Chem.MolFromSmarts("C(=O)[O;H,-]")),
    ("Sulfonamide", Chem.MolFromSmarts("S(=O)(=O)N")),
    ("Urea", Chem.MolFromSmarts("[NX3,NX4+][CX3](=[OX1])[NX3,NX4+]")),
    ("Amide", Chem.MolFromSmarts("[NX3][CX3](=[OX1])[#6]")),
    ("Oxadiazole/Thiadiazole", Chem.MolFromSmarts("[#16,#8]1:[#7]:[#7]:[#6]:[#6]1")),
    ("Guanidine/Amidine", Chem.MolFromSmarts("N=C(N)N")),
    ("Phenol", Chem.MolFromSmarts("c[OH]")),
    ("Ester", Chem.MolFromSmarts("C(=O)O[#6]")),
]


def classify_chemotype(mol: Chem.Mol | None) -> str:
    """Assign a coarse medicinal-chemistry functional-group label to *mol*."""
    if mol is None:
        return "Unknown"
    for name, pat in CHEMOTYPE_PATTERNS:
        if pat and mol.HasSubstructMatch(pat):
            return name
    return "Other"


def compute_circles(
    run_rel_path: str,
    results_dir: str = "results",
    min_p_active: float = 0.60,
    distance_threshold: float = 0.75,
) -> list[dict]:
    """Group active hits from ``candidates.csv`` into greedy ``#Circles`` clusters."""
    cand_file = Path(results_dir) / run_rel_path / "candidates.csv"
    if not cand_file.exists():
        raise FileNotFoundError(f"candidates.csv not found at: {cand_file}")

    df = pd.read_csv(cand_file)
    actives = df[df["p_active"] >= min_p_active].sort_values(
        ["p_active", "oracle_call"], ascending=[False, True]
    )

    gen = morgan_generator()
    max_sim = 1.0 - float(distance_threshold)
    centers_fp: list = []
    circles: list[dict] = []

    for _, row in actives.iterrows():
        mol = Chem.MolFromSmiles(row["canonical_smiles"])
        if mol is None:
            continue
        fp = gen.GetFingerprint(mol)

        if not centers_fp:
            centers_fp.append(fp)
            circles.append(
                {
                    "circle_id": 1,
                    "center_mol": mol,
                    "center_fp": fp,
                    "center_row": row,
                    "chem_class": classify_chemotype(mol),
                    "members": [row],
                    "member_fps": [fp],
                }
            )
            continue

        sims = DataStructs.BulkTanimotoSimilarity(fp, centers_fp)
        max_s = max(sims)
        if max_s < max_sim:
            centers_fp.append(fp)
            circles.append(
                {
                    "circle_id": len(centers_fp),
                    "center_mol": mol,
                    "center_fp": fp,
                    "center_row": row,
                    "chem_class": classify_chemotype(mol),
                    "members": [row],
                    "member_fps": [fp],
                }
            )
        else:
            best_c = sims.index(max_s)
            circles[best_c]["members"].append(row)
            circles[best_c]["member_fps"].append(fp)

    for circle in circles:
        if len(circle["members"]) > 1:
            rep2_row = circle["members"][1]
            rep2_fp = circle["member_fps"][1]
            circle["rep2_row"] = rep2_row
            circle["rep2_mol"] = Chem.MolFromSmiles(rep2_row["canonical_smiles"])
            circle["rep2_tc"] = float(
                DataStructs.TanimotoSimilarity(circle["center_fp"], rep2_fp)
            )
        else:
            circle["rep2_row"] = None
            circle["rep2_mol"] = None
            circle["rep2_tc"] = None

    return circles


def main() -> None:
    """Render a grid image of representative molecules from each ``#Circles`` cluster."""
    parser = argparse.ArgumentParser(
        description="View #Circles representative molecules."
    )
    parser.add_argument(
        "--run",
        type=str,
        default="29_pca_chembl_screen_cma_dd_minstd/seed_1",
        help="Run path under results/",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=2,
        choices=[1, 2],
        help="Representatives per circle (1 or 2)",
    )
    parser.add_argument(
        "--min-p", type=float, default=0.60, help="Min P(active) threshold"
    )
    parser.add_argument(
        "--out", type=str, default=None, help="Output image file (.png)"
    )
    args = parser.parse_args()

    circles = compute_circles(args.run, min_p_active=args.min_p)
    print(f"Loaded run: {args.run}")
    print(f"Total Circles: {len(circles)}")
    print(f"Total Active Hits: {sum(len(c['members']) for c in circles)}")

    mols, legends = [], []
    for c in circles:
        cid = c["circle_id"]
        crow = c["center_row"]
        p1 = float(crow["p_active"])
        call1 = int(crow.get("oracle_call", -1))
        mols.append(c["center_mol"])
        legends.append(
            f"Circle #{cid} [CENTER]\nP={p1:.3f} | {c['chem_class']}\nCall {call1}"
        )

        if args.reps == 2:
            if c["rep2_mol"] is not None:
                r2row = c["rep2_row"]
                p2 = float(r2row["p_active"])
                call2 = int(r2row.get("oracle_call", -1))
                tc = c["rep2_tc"]
                mols.append(c["rep2_mol"])
                legends.append(
                    f"Circle #{cid} [REP 2]\nP={p2:.3f} | Tc={tc:.2f}\nCall {call2}"
                )
            else:
                mols.append(Chem.Mol())
                legends.append(f"Circle #{cid}\n[Single Member]")

    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=2 if args.reps == 2 else 4,
        subImgSize=(340, 260) if args.reps == 2 else (260, 210),
        legends=legends,
        returnPNG=False,
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
        print(f"Saved visualization to: {out_path}")


if __name__ == "__main__":
    main()
