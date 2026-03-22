import torch
from torch_geometric.data import Dataset, Data
import lmdb
import pickle
from src.utils.atomic_features import center_complex, build_atom_mapping

class CrossDockedLMDBDataset(Dataset):
    def __init__(self, db_path: str, keys: list, ligand_elements: list = None, protein_elements: list = None, transform=None):
        super().__init__(root=None, transform=transform)
        self.db_path = db_path

        self.ligand_elements = ligand_elements if ligand_elements is not None else [6, 7, 8, 9, 15, 16, 17, 35, 53]
        self.protein_elements = protein_elements if protein_elements is not None else [6, 7, 8, 16]

        lig_dict, self.lig_unk, self.num_lig_classes = build_atom_mapping(self.ligand_elements)
        prot_dict, self.prot_unk, self.num_prot_classes = build_atom_mapping(self.protein_elements)

        self.lig_lut = torch.full((119,), self.lig_unk, dtype=torch.long)
        for atom_num, idx in lig_dict.items():
            self.lig_lut[int(atom_num)] = idx
        
        self.prot_lut = torch.full((119,), self.prot_unk, dtype=torch.long)
        for atom_num, idx in prot_dict.items():
            self.prot_lut[int(atom_num)] = idx

        env = lmdb.open(db_path, readonly=True, create=False, lock=False)
        with env.begin(write=False) as txn:
            cursor = txn.cursor()
            valid_lmdb_keys = set(cursor.iternext(keys=True, values=False))
        env.close()

        self.keys = [k for k in keys if str(k).encode("ascii") in valid_lmdb_keys]
        
        missing = len(keys) - len(self.keys)
        print(f"Dataset: Запрошено {len(keys)} ключей. Найдено в LMDB: {len(self.keys)}. Пропущено битых: {missing}")

        self.env = None
        self.txn = None

    def _init_db(self):
        self.env = lmdb.open(
            self.db_path,
            readonly=True,
            create=False,
            lock=False,
            readahead=False,
            meminit=False,
        )
        self.txn = self.env.begin(write=False)

    def len(self):
        return len(self.keys)
    
    def get(self, idx):
        if self.env is None:
            self._init_db()
        
        key_int = self.keys[idx]
        key_bytes = str(key_int).encode("ascii")
        data_bytes = self.txn.get(key_bytes)

        if data_bytes is None:
            raise KeyError(f"Ключ {key_bytes} не найден в базе данных LMDB.")
        
        raw_data = pickle.loads(data_bytes)        
        
        pos_ligand = raw_data["ligand_pos"].to(torch.float32)
        raw_x_ligand = raw_data["ligand_element"].to(torch.long)
        raw_x_ligand = torch.clamp(raw_x_ligand, max=118)
        x_ligand = self.lig_lut[raw_x_ligand]

        pos_protein = raw_data["protein_pos"].to(torch.float32)
        raw_x_protein = raw_data["protein_element"].to(torch.long)

        raw_x_protein = torch.clamp(raw_x_protein, max=118)
        x_protein = self.prot_lut[raw_x_protein]

        centered_lig, centered_prot = center_complex(pos_ligand, pos_protein)

        pos_total = torch.cat([centered_lig, centered_prot], dim=0)
        x_total = torch.cat([x_ligand, x_protein], dim=0)

        is_ligand = torch.zeros(pos_total.size(0), dtype=torch.bool)
        is_ligand[:centered_lig.size(0)] = True 

        data = Data(
            pos=pos_total,
            x=x_total,
            is_ligand=is_ligand,
        )

        return data