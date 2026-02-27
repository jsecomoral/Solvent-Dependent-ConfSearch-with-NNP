import os
import argparse
import psutil
import torch
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import AllChem, rdFreeSASA, Draw
from tqdm import tqdm
from fpdf import FPDF
from fpdf.enums import XPos, YPos

# --- WARNING SUPPRESSION ---
os.environ['TORCHANI_NO_WARN_EXTENSIONS'] = '1'
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# --- CONFIGURATION ---
SOLVENT_MENU = {
    "gas":        {"gamma": 0.000, "desc": "Gas Phase"},
    "water":      {"gamma": 0.072, "desc": "Water"},
    "ethanol":    {"gamma": 0.022, "desc": "Ethanol"},
    "chloroform": {"gamma": 0.027, "desc": "Chloroform"},
    "hexane":     {"gamma": 0.018, "desc": "n-Hexane"}
}
HARTREE_TO_KCAL_MOL = 627.509
R_KCAL = 0.0019872
TEMP = 298.15

class ReSCoSSReport(FPDF):
    """
    Subroutine: PDF Template Definition.
    Importance: Standardizes results for professional reporting.
    """
    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 10, "ReSCoSS Conformational Analysis Summary", align="C", 
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

def load_nnp_model(model_name, device):
    """
    Subroutine: Model Loader.
    Importance: Loads the specific NNP engine (ANI-2x or AIMNet2).
    """
    try:
        if model_name == "ani2x":
            import torchani
            return torchani.models.ANI2x(periodic_table_index=True).to(device)
        elif model_name == "aimnet2":
            import aimnet2
            return aimnet2.load_aimnet2_model(model="production", device=device)
    except Exception as e:
        print(f"[-] Error loading engine {model_name}: {e}")
    return None

def optimize_geometry(model, model_name, elements, coordinates, charge, device):
    """
    Subroutine: Geometry Optimization.
    Importance: Transitions RDKit conformers to local minima via L-BFGS.
    """
    coordinates = coordinates.clone().detach().requires_grad_(True)
    optimizer = torch.optim.LBFGS([coordinates], lr=0.1, history_size=10, max_iter=200)

    def closure():
        optimizer.zero_grad()
        if model_name == "ani2x":
            _, energy = model((elements, coordinates))
        elif model_name == "aimnet2":
            c = torch.tensor([charge], device=device).float()
            out = model(dict(coordinates=coordinates, species=elements, charge=c))
            energy = out['energy']
        else:
            energy = torch.tensor(0.0)
        energy.backward()
        return energy

    optimizer.step(closure)
    return coordinates.detach(), closure().item()

def generate_pdf_report(results, plot_path, mol_img_path, output_name):
    """
    Subroutine: Report Generation.
    Importance: Compiles numerical and visual data into a finalized PDF document.
    """
    pdf = ReSCoSSReport()
    pdf.add_page()
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "1. Chemical Structure & Distribution", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if os.path.exists(mol_img_path):
        pdf.image(mol_img_path, x=75, w=60)
    pdf.ln(5)
    
    if os.path.exists(plot_path):
        pdf.image(plot_path, x=15, w=180)
    pdf.ln(10)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "2. Stability Table (Top Conformers)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(30, 8, "ID", border=1)
    pdf.cell(60, 8, "Rel. Energy (kcal/mol)", border=1)
    pdf.cell(50, 8, "Population (%)", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    
    pdf.set_font("Helvetica", "", 10)
    for res in results[:15]:
        pdf.cell(30, 8, str(res['id']), border=1)
        pdf.cell(60, 8, f"{res['rel_e']:.4f}", border=1)
        pdf.cell(50, 8, f"{res['pop']:.2f}%", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.output(output_name)
    return output_name

def process_molecule(smiles, n_conf, rmsd_threshold, solvent_key, model_name, summary_name):
    """
    Subroutine: Main Orchestrator.
    Importance: Manages the life cycle of the calculation, hardware profiling, and cleanup.
    """
    start_time = time.time()
    
    # Initial hardware stats
    process = psutil.Process(os.getpid())
    peak_ram = 0.0
    num_cpus = psutil.cpu_count(logical=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    solvent_data = SOLVENT_MENU.get(solvent_key, SOLVENT_MENU["gas"])
    
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    charge = Chem.GetFormalCharge(mol)
    
    model = load_nnp_model(model_name, device)
    if not model: model = load_nnp_model("ani2x", device); model_name = "ani2x"

    params = AllChem.ETKDGv3()
    params.pruneRmsThresh = rmsd_threshold
    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=params))
    
    elements = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()], device=device).unsqueeze(0)
    results = []

    for cid in tqdm(conf_ids, desc="Optimizing conformers"):
        # Monitoring Peak RAM (in MB)
        current_ram = process.memory_info().rss / (1024 * 1024)
        if current_ram > peak_ram:
            peak_ram = current_ram

        pos = mol.GetConformer(cid).GetPositions()
        coords_in = torch.tensor(pos, device=device).unsqueeze(0).float()
        coords_opt, e_gas = optimize_geometry(model, model_name, elements, coords_in, charge, device)
        
        conf_ptr = mol.GetConformer(cid)
        for i, p in enumerate(coords_opt.squeeze(0).cpu().numpy()):
            conf_ptr.SetAtomPosition(i, p.tolist())
            
        radii = rdFreeSASA.classifyAtoms(mol)
        sasa = rdFreeSASA.CalcSASA(mol, radii, confIdx=cid)
        results.append({'id': int(cid), 'energy_gas': e_gas, 'sasa': sasa})

    # Calculations
    e_gas_kcal = np.array([r['energy_gas'] for r in results]) * HARTREE_TO_KCAL_MOL
    sasa_vals = np.array([r['sasa'] for r in results])
    e_total = e_gas_kcal + (sasa_vals * solvent_data['gamma'] * 10.0)
    
    rel_e = e_total - np.min(e_total)
    exp_f = np.exp(-rel_e / (R_KCAL * TEMP))
    pops = (exp_f / np.sum(exp_f)) * 100
    for i, r in enumerate(results): r['rel_e'], r['pop'] = rel_e[i], pops[i]
    results.sort(key=lambda x: x['rel_e'])

    # Visual assets
    plot_path = "temp_plot.png"
    mol_img_path = "temp_mol.png"
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=[str(r['id']) for r in results[:15]], y=[r['pop'] for r in results[:15]], 
                hue=[str(r['id']) for r in results[:15]], palette="viridis", legend=False)
    plt.savefig(plot_path); plt.close()
    
    Draw.MolToFile(mol, mol_img_path, size=(400, 400))

    # PDF Report
    generate_pdf_report(results, plot_path, mol_img_path, summary_name)

    # --- CLEANUP ---
    for f in [plot_path, mol_img_path]:
        if os.path.exists(f):
            os.remove(f)

    # --- FINAL RESOURCE REPORT (CLEAN OUTPUT) ---
    total_time = time.time() - start_time
    print("-" * 30)
    print(f"Execution Time: {total_time:.2f} s")
    print(f"Peak RAM Usage: {peak_ram:.2f} MB")
    print(f"CPUs Utilized:  {num_cpus}")
    print(f"Report Saved:   {summary_name}")
    print("-" * 30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReSCoSS Optimized Workflow (2026)")
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--model", default="ani2x", choices=["ani2x", "aimnet2"])
    parser.add_argument("--solvent", default="gas", choices=list(SOLVENT_MENU.keys()))
    parser.add_argument("--nconf", type=int, default=50)
    parser.add_argument("--rmsd", type=float, default=0.5)
    parser.add_argument("--summary", default="summary_report.pdf")
    
    args = parser.parse_args()
    process_molecule(args.smiles, args.nconf, args.rmsd, args.solvent, args.model, args.summary)
