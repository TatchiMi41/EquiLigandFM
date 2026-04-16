from rdkit import Chem

protein_file = 'outputs/2h9i_clear.pdb'  # Тот самый белок, который ты кидал в нейросеть
ligand_file = 'outputs/ligand_57.sdf' # Твой лучший лиганд
output_file = 'outputs/plip_complex_57.pdb'   # Итоговый файл для PLIP

print("Читаем лиганд...")
mol = Chem.SDMolSupplier(ligand_file, sanitize=False)[0]

for i, atom in enumerate(mol.GetAtoms()):
    info = Chem.AtomPDBResidueInfo()
    info.SetResidueName('LIG')
    info.SetChainId('Z')
    info.SetResidueNumber(1)
    info.SetIsHeteroAtom(True)
    info.SetName(f"{atom.GetSymbol()}{i+1:<3}") 
    atom.SetMonomerInfo(info)

Chem.MolToPDBFile(mol, 'temp_ligand.pdb')

print("Склеиваем файлы...")
with open(protein_file, 'r') as f_prot, \
     open('temp_ligand.pdb', 'r') as f_lig, \
     open(output_file, 'w') as f_out:
    
    # Пишем белок, пропуская слово END в конце
    for line in f_prot:
        if not line.startswith('END'):
            f_out.write(line)
            
    f_out.write('TER\n') # Ставим границу
    
    # Пишем лиганд (RDKit сам сгенерировал правильные HETATM и CONECT)
    for line in f_lig:
        f_out.write(line)

print(f"Готово! Загружай {output_file} в PLIP!")