from rdkit import Chem

mol = Chem.SDMolSupplier('outputs/ligand_57.sdf')[0]

for atom in mol.GetAtoms():
    info = Chem.AtomPDBResidueInfo()
    info.SetResidueName('LIG')
    info.SetChainId('Z')
    info.SetResidueNumber(1)
    atom.SetMonomerInfo(info)

Chem.MolToPDBFile(mol, 'outputs/ligand_57_fixed.pdb')