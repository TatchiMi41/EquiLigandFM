import os
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from pydantic import BaseModel
from typing import Optional
import uvicorn
import torch
from rdkit import Chem
import io

from data.atomic_features import process_molecule, ALLOWED_PROTEIN_ATOM_TYPES