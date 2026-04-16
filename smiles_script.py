from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import AllChem

sdf_files = {
    "Ligand_57": "outputs/ligand_57.sdf",
    "Ligand_275": "outputs/ligand_275.sdf",
    "Ligand_573": "outputs/ligand_573.sdf",
    "Ligand_344": "outputs/ligand_344.sdf"
}

mols = []
labels = []

for name, path in sdf_files.items():
    suppl = Chem.SDMolSupplier(path)
    mol = next(suppl)
    if mol is not None:
        smiles = Chem.MolToSmiles(mol)
        print(f"{name} SMILES: {smiles}")
        
        AllChem.Compute2DCoords(mol)
        mols.append(mol)
        labels.append(name)

img = Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(400, 400), legends=labels)
img.save("diploma_2d_structures.png")