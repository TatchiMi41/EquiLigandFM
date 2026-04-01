from rdkit import Chem
from rdkit.Chem import AllChem

def flatten_rings_tethered(input_sdf, output_sdf):
    # 1. Загружаем твою "сырую" сгенерированную молекулу (с кривыми кольцами)
    mol = Chem.SDMolSupplier(input_sdf)[0]
    if mol is None:
        print(f"Ошибка загрузки {input_sdf}")
        return
        
    # 2. Обязательно добавляем водороды для правильной геометрии
    mol_h = Chem.AddHs(mol, addCoords=True)
    
    # 3. Инициализируем силовое поле MMFF94 (золотой стандарт для плоской органики)
    mp = AllChem.MMFFGetMoleculeProperties(mol_h)
    ff = AllChem.MMFFGetMoleculeForceField(mol_h, mp)
    
    if ff is not None:
        # 4. СТАВИМ "ПРУЖИНЫ" (Tethered Constraints)
        for i in range(mol_h.GetNumAtoms()):
            # Привязываем только тяжелые атомы (водороды крутятся свободно)
            if mol_h.GetAtomWithIdx(i).GetAtomicNum() > 1:
                # maxDispl=0.3 разрешает атому сдвинуться максимум на 0.3 Ангстрема.
                # Этого хватит, чтобы кольцо стало плоским, но молекула не улетела в стену белка!
                ff.MMFFAddPositionConstraint(i, maxDispl=0.3, forceConstant=10.0)
                
        # 5. Запускаем аккуратную минимизацию
        ff.Minimize(maxIts=1000)
    
    # 6. Убираем водороды и сохраняем идеальный результат
    mol_final = Chem.RemoveHs(mol_h)
    writer = Chem.SDWriter(output_sdf)
    writer.write(mol_final)
    writer.close()
    print(f"Готово! Идеальная молекула сохранена в {output_sdf}")

# Использование: напиши названия своих файлов
flatten_rings_tethered("ligand_187.sdf", "perfect_ligand_187.sdf")
flatten_rings_tethered("ligand_939.sdf", "perfect_ligand_939.sdf")