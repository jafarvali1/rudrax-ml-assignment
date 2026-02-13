"""
Utility functions for the ML pipeline
"""

import pickle
from pathlib import Path
from typing import Dict


def load_label_mapping(path: str = "models/label_mapping.pkl") -> Dict[int, str]:
    """Load the label mapping dictionary"""
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_label_mapping(mapping: Dict[int, str], path: str = "models/label_mapping.pkl"):
    """Save the label mapping dictionary"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(mapping, f)
