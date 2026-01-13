# Diagnostic script - run this on your Model 2
# Create: diagnose_model.py

import torch
import inspect
from pathlib import Path

def analyze_model_structure(model_path):
    """
    Understand what makes the model avatar-specific
    """
    
    # Load the model
    checkpoint = torch.load(model_path, map_location='cpu')
    
    print("=== Model Analysis ===")
    print(f"Keys in checkpoint: {checkpoint.keys()}")
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Find avatar-specific layers
    avatar_layers = []
    for key in state_dict.keys():
        if any(x in key.lower() for x in ['avatar', 'identity', 'person', 'reference']):
            avatar_layers.append(key)
            print(f"Avatar-specific layer: {key} - Shape: {state_dict[key].shape}")
    
    # Check for reference image encoder
    if any('reference' in k for k in state_dict.keys()):
        print("\n⚠️  Model uses reference image encoding")
        print("Solution: Need to process custom avatar through reference encoder")
    
    # Check for identity features
    if any('identity' in k for k in state_dict.keys()):
        print("\n⚠️  Model uses identity embeddings")
        print("Solution: Need to extract and inject custom identity features")
    
    return avatar_layers

# Run this to understand your model
analyze_model_structure("path/to/your/model2/checkpoint.pth")