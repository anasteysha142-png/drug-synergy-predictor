import os, io, html, json, warnings
from urllib.parse import quote
from collections import defaultdict

import numpy as np
import pandas as pd
import torch, torch.nn as nn
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gradio as gr
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors, Draw, AllChem, rdFingerprintGenerator

warnings.filterwarnings('ignore')
RDLogger.DisableLog('rdApp.*')
torch.set_num_threads(1)

# ---------- Files (current folder) ----------
CELL_COL = 'Cell_Line_ID'
df = pd.read_csv('cleaned_synergy.csv')
with open('feature_names.json', encoding='utf-8') as f:
    fn = json.load(f)

ckpt = torch.load('mlp_full_demo.pt', map_location='cpu', weights_only=False)
aux = joblib.load('scaler_full.pkl')
assert aux['feature_names'] == fn['full'], "feature_names.json does not match scaler_full.pkl"


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=(512, 256, 128), dropout=0.3):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.net = nn.Sequential(*layers, nn.Linear(prev, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


net = MLP(ckpt['in_dim']); net.load_state_dict(ckpt['state_dict']); net.eval()
scaler, num_idx, bg_mean = aux['scaler'], aux['num_idx'], aux['bg_mean']
y_mean, y_std = aux['y_mean'], aux['y_std']
cell_to_idx = {c: i for i, c in enumerate(aux['cell_lines'])}

# Drug name -> SMILES dictionary
if {'Drug1_ID', 'Drug2_ID'} <= set(df.columns):
    lib = pd.concat([df[['Drug1_ID', 'Drug1']].set_axis(['name', 'smiles'], axis=1),
                     df[['Drug2_ID', 'Drug2']].set_axis(['name', 'smiles'], axis=1)])
    lib = lib.astype(str).drop_duplicates('name')
else:
    smis = pd.unique(pd.concat([df['Drug1'], df['Drug2']]).astype(str))
    lib = pd.DataFrame({'name': [f'Drug_{i+1}' for i in range(len(smis))], 'smiles': smis})
name2smi = dict(zip(lib['name'], lib['smiles']))
smi2name = {v: k for k, v in name2smi.items()}

# Single-molecule features (same as notebook 02)
morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
DESC = {'MolWt': Descriptors.MolWt, 'MolLogP': Crippen.MolLogP, 'TPSA': rdMolDescriptors.CalcTPSA,
        'NumHDonors': Lipinski.NumHDonors, 'NumHAcceptors': Lipinski.NumHAcceptors,
        'NumRotatableBonds': Lipinski.NumRotatableBonds, 'RingCount': rdMolDescriptors.CalcNumRings,
        'FractionCSP3': rdMolDescriptors.CalcFractionCSP3}


def mol_blocks(mol):
    H, B = Chem.rdchem.HybridizationType, Chem.rdchem.BondType
    atoms, bonds = list(mol.GetAtoms()), [b.GetBondType() for b in mol.GetBonds()]
    hyb, ch = [a.GetHybridization() for a in atoms], [a.GetFormalCharge() for a in atoms]
    atomic = np.array([sum(a.GetTotalNumHs() for a in atoms),
                       sum(h == H.SP for h in hyb), sum(h == H.SP2 for h in hyb), sum(h == H.SP3 for h in hyb),
                       sum(a.GetIsAromatic() for a in atoms), sum(ch), sum(map(abs, ch)),
                       sum(b == B.SINGLE for b in bonds), sum(b == B.DOUBLE for b in bonds),
                       sum(b == B.TRIPLE for b in bonds), sum(b == B.AROMATIC for b in bonds)], dtype=np.float32)
    desc = np.array([f(mol) for f in DESC.values()], dtype=np.float32)
    return morgan.GetFingerprintAsNumPy(mol).astype(np.float32), atomic, desc


def pair_vector(bA, bB, cell):
    parts = [p for a, b in zip(bA, bB) for p in (a + b, np.abs(a - b))]
    onehot = np.zeros(len(cell_to_idx), dtype=np.float32)
    onehot[cell_to_idx[str(cell)]] = 1.0
    return np.concatenate(parts + [onehot])


# Sanity check: feature vector length matches the model input
_m = Chem.MolFromSmiles(df['Drug1'].iloc[0])
assert len(pair_vector(mol_blocks(_m), mol_blocks(_m), aux['cell_lines'][0])) == ckpt['in_dim'], \
    "Feature vector length does not match the model input!"

canon = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
cmap = {s: canon(s) for s in name2smi.values()}
known = set(cmap.values())
exp_y = defaultdict(list)
for s1, s2, c, v in zip(df['Drug1'].astype(str), df['Drug2'].astype(str), df[CELL_COL].astype(str), df['Y']):
    exp_y[(frozenset((cmap[s1], cmap[s2])), c)].append(float(v))


def explain(x_s, steps=32):
    """Integrated Gradients from the 'average pair' to the input pair; result in Y units."""
    x, base = torch.tensor(x_s)[None], torch.tensor(bg_mean)[None]
    pts = (base + torch.linspace(1 / steps, 1, steps)[:, None] * (x - base)).requires_grad_(True)
    net(pts).sum().backward()
    return ((x - base)[0] * pts.grad.mean(0)).numpy() * y_std


def pretty(n):
    if n.startswith('cell__'):
        return f"Cell line {n[6:]}"
    base, kind = n.rsplit('__', 1)
    return f"{base.replace('morgan_bit_', 'Morgan bit ')} [{'A+B' if kind == 'sum' else '|A-B|'}]"


def explain_plot(attr, pred):
    o = np.argsort(np.abs(attr))[::-1][:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh([pretty(aux['feature_names'][i]) for i in o], attr[o],
            color=['#2E9E5B' if v > 0 else '#C44E52' for v in attr[o]])
    ax.axvline(0, color='black', lw=0.8)
    ax.set_xlabel('Contribution to Predicted Loewe Score\nGreen: promotes synergy | Red: promotes antagonism')
    ax.set_title(f'Top-10 Feature Contributions to Prediction ({pred:.1f})')
    fig.tight_layout(); plt.close(fig)
    return fig


def to_pil(img):
    data = getattr(img, 'data', None)
    if isinstance(data, bytes):
        return Image.open(io.BytesIO(data)).convert('RGB')
    buf = io.BytesIO(); img.save(buf, format='PNG'); buf.seek(0)
    return Image.open(buf).convert('RGB')


def draw_pair(molA, molB, labA, labB):
    return to_pil(Draw.MolsToGridImage([molA, molB], molsPerRow=2, subImgSize=(420, 340),
                                       legends=[labA, labB]))


def view3d(mol, title):
    mh = Chem.AddHs(mol)
    ok = AllChem.EmbedMolecule(mh, randomSeed=42, maxAttempts=100)
    if ok != 0:
        ok = AllChem.EmbedMolecule(mh, randomSeed=42, useRandomCoords=True, maxAttempts=100)
    head = f"<b>{html.escape(title)}</b>"
    if ok != 0:
        return f"<div style='flex:1'>{head}<p>Could not generate a 3D conformation (e.g., a metal atom in the structure).</p></div>"
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=200)
    except Exception:
        pass
    page = ("<html><body style='margin:0'><div id='v' style='width:100%;height:320px;position:relative'></div>"
            "<script src='https://3Dmol.org/build/3Dmol-min.js'></script><script>"
            "var v=$3Dmol.createViewer('v',{backgroundColor:'white'});"
            f"v.addModel({json.dumps(Chem.MolToMolBlock(mh))},'sdf');"
            "v.setStyle({},{stick:{radius:0.15},sphere:{scale:0.25}});v.zoomTo();v.render();</script></body></html>")
    return (f"<div style='flex:1;min-width:300px'>{head}<iframe srcdoc=\"{html.escape(page)}\" "
            "style='width:100%;height:335px;border:1px solid #ccc;border-radius:8px;background:white'></iframe></div>")


def refs_html(items):
    cards = []
    for side, mol, lab, custom in items:
        smi, formula = Chem.MolToSmiles(mol), rdMolDescriptors.CalcMolFormula(mol)
        if custom:
            links = (f"<a href='https://pubchem.ncbi.nlm.nih.gov/#query={quote(smi, safe='')}' target='_blank'>PubChem (structure search by SMILES)</a>"
                     "<br><small>The name of a custom molecule is unknown, so DrugBank and PubMed links are unavailable.</small>")
        else:
            n = quote(lab, safe='')
            links = (f"<a href='https://pubchem.ncbi.nlm.nih.gov/#query={n}' target='_blank'>PubChem</a> · "
                     f"<a href='https://go.drugbank.com/unearth/q?query={n}&searcher=drugs' target='_blank'>DrugBank</a> · "
                     f"<a href='https://pubmed.ncbi.nlm.nih.gov/?term={quote(lab + ' AND (cancer OR tumor)', safe='')}' target='_blank'>PubMed</a>")
        cards.append(
            "<div style='flex:1;min-width:280px;border:1px solid var(--border-color-primary);border-radius:10px;padding:12px'>"
            f"<h4 style='margin:0 0 6px'>Drug {side}: {html.escape(lab)}</h4>"
            f"<b>Molecular Formula:</b> {formula}<br><b>Canonical SMILES:</b><br>"
            f"<code style='word-break:break-all'>{html.escape(smi)}</code><br><br>{links}</div>")
    src = ("<p style='margin-top:12px'><b>Data sources:</b> OncoPolyPharmacology (O'Neil et al., 2016) via "
           "<a href='https://tdcommons.ai/multi_pred_tasks/drugsyn' target='_blank'>PyTDC</a> and "
           "<a href='https://drugcomb.org' target='_blank'>DrugComb</a>; "
           "<a href='https://pubmed.ncbi.nlm.nih.gov/?term=O%27Neil+unbiased+oncology+compound+screen+combination' target='_blank'>publication on PubMed</a>. "
           "The links open a search by drug name; see the database pages for the mechanism of action and targets.</p>")
    return f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{''.join(cards)}</div>{src}"


NEW = '— custom SMILES —'


def resolve(name, custom, side):
    custom = (custom or '').strip()
    if custom:
        mol = Chem.MolFromSmiles(custom)
        if mol is None:
            raise gr.Error(f"Drug {side}: invalid SMILES.")
        return mol, f"Custom molecule {side}", Chem.MolToSmiles(mol) not in known, True
    if name in name2smi:
        return Chem.MolFromSmiles(name2smi[name]), name, False, False
    raise gr.Error(f"Drug {side}: select from the list or enter a SMILES.")


def category(v):
    return '🟢 Synergy' if v > 10 else '🔴 Antagonism' if v < -10 else '🟡 Additivity'


def predict_synergy(nameA, smiA, nameB, smiB, cell):
    molA, labA, newA, cuA = resolve(nameA, smiA, 'A')
    molB, labB, newB, cuB = resolve(nameB, smiB, 'B')
    if cell not in cell_to_idx:
        raise gr.Error("Select a cell line.")
    bA, bB = mol_blocks(molA), mol_blocks(molB)
    x = pair_vector(bA, bB, cell)
    x_s = x.copy(); x_s[num_idx] = scaler.transform(x[None, num_idx])[0]
    with torch.no_grad():
        pred = float(net(torch.tensor(x_s)[None]).item() * y_std + y_mean)

    text = (f"## {category(pred)}\n**Predicted Loewe Score: {pred:.1f}**  \n"
            f"{labA} + {labB}, cell line **{cell}**\n")
    key = (frozenset((Chem.MolToSmiles(molA), Chem.MolToSmiles(molB))), str(cell))
    if key in exp_y:
        text += f"\nMeasured in the dataset: Y = {np.mean(exp_y[key]):.1f} (this pair may have been in the training data).\n"
    if newA or newB:
        text += ("\n⚠️ **New molecule not seen by the model**: this is an extrapolation; the average error "
                 "on unseen drugs is ≈ 12 Loewe units (Cold-Drug Split MAE = 12.39).\n")

    d = list(DESC)
    colA, colB = f"Drug A · {labA}", f"Drug B · {labB}"
    rows = [(n, round(float(bA[2][d.index(n)]), 2), round(float(bB[2][d.index(n)]), 2))
            for n in ('MolWt', 'MolLogP', 'TPSA', 'NumHDonors', 'NumHAcceptors')]
    rows.append(('Aromatic Atoms', int(bA[1][4]), int(bB[1][4])))
    table = pd.DataFrame(rows, columns=['Property', colA, colB])

    html3d = f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{view3d(molA, labA)}{view3d(molB, labB)}</div>"
    refs = refs_html([('A', molA, labA, cuA), ('B', molB, labB, cuB)])
    return text, explain_plot(explain(x_s), pred), draw_pair(molA, molB, labA, labB), table, html3d, refs


# ---------- Interface ----------
def pick(q):
    r = df.loc[(df['Y'] - df['Y'].quantile(q)).abs().idxmin()]
    return smi2name[str(r['Drug1'])], smi2name[str(r['Drug2'])], str(r[CELL_COL]), float(r['Y'])


sA, sB, sC, sY = pick(0.99)     # synergy
aA, aB, aC, aY = pick(0.005)    # antagonism

TAMOXIFEN = 'CC/C(=C(\\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1'
choices = [NEW] + sorted(name2smi)
examples = [[sA, '', sB, '', sC], [aA, '', aB, '', aC], [sA, '', NEW, TAMOXIFEN, sC]]

INTRO = """
# 💊 Anticancer Drug Synergy Predictor
An intelligent screening tool that predicts the **synergy of a pair of therapeutic compounds** in a specific cancer
cell line from their chemical structure and physicochemical properties alone. The model is a neural network (MLP)
trained on the OncoPolyPharmacology dataset. It is intended for preliminary selection of drug combinations
and does not replace experimental validation.

**How to use**
1. Select Drug A and Drug B from the lists, or enter a custom SMILES.
2. Select a cell line.
3. Click **Predict Synergy** to get the prediction, an explanation of the contributing factors, molecular structures and drug references.

| Loewe score | Interpretation |
|---|---|
| **> 10** | 🟢 Synergy |
| **-10 to 10** | 🟡 Additivity |
| **< -10** | 🔴 Antagonism |
"""

with gr.Blocks(theme=gr.themes.Soft(), title="Anticancer Drug Synergy Predictor") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column():
            dA = gr.Dropdown(choices, value=choices[1], label="Drug A")
            tA = gr.Textbox(label="…or Custom SMILES (Drug A)", placeholder="e.g. CCO")
        with gr.Column():
            dB = gr.Dropdown(choices, value=choices[2], label="Drug B")
            tB = gr.Textbox(label="…or Custom SMILES (Drug B)", placeholder="e.g. CC(=O)O")
        with gr.Column():
            cell = gr.Dropdown(aux['cell_lines'], value=aux['cell_lines'][0], label="Cell Line")
            btn = gr.Button("🔬 Predict Synergy", variant="primary")

    with gr.Tabs():
        with gr.Tab("1 · Prediction & Explanation"):
            verdict = gr.Markdown()
            plot = gr.Plot(label="Feature Contribution Plot")
        with gr.Tab("2 · Molecules & Properties"):
            img = gr.Image(label="2D Structures", type="pil", show_label=True)
            tab = gr.Dataframe(label="Physicochemical Properties", interactive=False, wrap=True)
            h3d = gr.HTML(label="3D Conformations (rotate with the mouse)")
        with gr.Tab("3 · Drug Reference & External Databases"):
            refs = gr.HTML()

    ins, outs = [dA, tA, dB, tB, cell], [verdict, plot, img, tab, h3d, refs]
    btn.click(predict_synergy, ins, outs)
    gr.Examples(examples, inputs=ins, outputs=outs, fn=predict_synergy, cache_examples=False,
                run_on_click=True, label="Examples: synergy / antagonism / new drug")
    gr.Markdown("*A custom SMILES takes priority over the list selection. Demonstration prototype, not a medical tool.*")

demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
