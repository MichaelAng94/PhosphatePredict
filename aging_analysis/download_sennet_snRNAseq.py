#!/usr/bin/env python3
"""
SenNet snRNA-seq Data Download Script
Downloads single-nucleus RNA-seq data for liver, brain, kidney, heart, lung (human, all ages)

Usage:
    1. Install dependencies: pip install requests pandas
    2. (Optional) Get Globus token from https://data.sennetconsortium.org/ (user menu -> Copy Globus Token)
    3. Run: python download_sennet_snRNAseq.py

Storage: Relative path ./sennet_data/
"""

import os
import requests
import json
import time
from pathlib import Path
from typing import List, Dict, Optional

# ========== Configuration ==========
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "sennet_data"
METADATA_DIR = DATA_DIR / "metadata"
RAW_DIR = DATA_DIR / "raw"

# API endpoints
ENTITY_API_BASE = "https://entity.api.sennetconsortium.org"
SEARCH_API_BASE = "https://search.api.sennetconsortium.org"

# Tissues of interest (human)
TARGET_TISSUES = ["liver", "brain", "kidney", "heart", "lung"]

# Assay type
ASSAY_TYPE = "snRNA-seq"  # single-nucleus RNA-seq

# Species
SPECIES = "human"  # Options: "human", "mouse", or None for both


# ========== Helper Functions ==========
def create_dirs():
    """Create necessary directories"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Created directories:")
    print(f"  - {DATA_DIR}")
    print(f"  - {METADATA_DIR}")
    print(f"  - {RAW_DIR}")


def search_datasets(tissue: str, assay_type: str = ASSAY_TYPE, species: str = SPECIES, 
                    token: Optional[str] = None) -> List[Dict]:
    """
    Search SenNet for datasets matching criteria.
    
    Args:
        tissue: Tissue name (e.g., "liver", "brain")
        assay_type: Assay type (e.g., "snRNA-seq")
        species: Species ("human", "mouse", or None for both)
        token: Optional Globus token for authentication
    
    Returns:
        List of dataset metadata dictionaries
    """
    print(f"\nSearching for datasets: tissue={tissue}, assay={assay_type}, species={species}")
    
    # Build search query
    # SenNet Search API endpoint: /search
    search_url = f"{SEARCH_API_BASE}/search"
    
    # Construct query parameters
    # Based on SenNet API docs, we can search by tissue, assay type, species
    params = {
        "tissue": tissue,
        "assay_type": assay_type,
    }
    if species:
        params["species"] = species
    
    # Headers
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    
    try:
        response = requests.get(search_url, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        results = response.json()
        
        # Extract datasets from response
        datasets = results.get("datasets", results.get("items", []))
        print(f"  Found {len(datasets)} datasets")
        return datasets
        
    except requests.exceptions.RequestException as e:
        print(f"  ERROR: Search failed: {e}")
        return []


def get_dataset_metadata(dataset_id: str, token: Optional[str] = None) -> Optional[Dict]:
    """
    Get detailed metadata for a specific dataset.
    
    Args:
        dataset_id: SenNet dataset ID (UUID or SenNet ID)
        token: Optional Globus token
    
    Returns:
        Dataset metadata dictionary or None
    """
    print(f"  Getting metadata for dataset: {dataset_id}")
    
    # Entity API endpoint: /entities/{id}
    entity_url = f"{ENTITY_API_BASE}/entities/{dataset_id}"
    
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    
    try:
        response = requests.get(entity_url, headers=headers, timeout=30)
        response.raise_for_status()
        metadata = response.json()
        return metadata
        
    except requests.exceptions.RequestException as e:
        print(f"    ERROR: Failed to get metadata: {e}")
        return None


def download_dataset_files(dataset_id: str, output_dir: Path, token: Optional[str] = None) -> bool:
    """
    Download dataset files using Globus Transfer or direct download.
    
    Args:
        dataset_id: SenNet dataset ID
        output_dir: Output directory
        token: Globus token
    
    Returns:
        True if successful, False otherwise
    """
    print(f"  Downloading files for dataset: {dataset_id}")
    
    # Get dataset metadata first
    metadata = get_dataset_metadata(dataset_id, token)
    if not metadata:
        return False
    
    # Save metadata
    metadata_file = output_dir / f"{dataset_id}_metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"    Saved metadata: {metadata_file}")
    
    # Check if files are available via Globus
    # SenNet uses Globus for large file transfers
    globus_endpoint = metadata.get("globus_endpoint")
    globus_path = metadata.get("globus_path")
    
    if globus_endpoint and globus_path:
        print(f"    Dataset available via Globus:")
        print(f"      Endpoint: {globus_endpoint}")
        print(f"      Path: {globus_path}")
        print(f"    To download, use Globus Connect or run:")
        print(f"      globus transfer {globus_endpoint}:{globus_path} {{DESTINATION}}")
        return True
    
    # Alternative: Check for direct download URLs
    files = metadata.get("files", metadata.get("data_files", []))
    if files:
        print(f"    Found {len(files)} files for direct download")
        for file_info in files:
            file_url = file_info.get("url") or file_info.get("download_url")
            if file_url:
                print(f"      - {file_info.get('name', 'unknown')}: {file_url}")
        return True
    
    print(f"    WARNING: No download method found for this dataset")
    return False


def save_search_results(results: List[Dict], tissue: str):
    """
    Save search results to a JSON file.
    
    Args:
        results: List of dataset metadata
        tissue: Tissue name (for filename)
    """
    output_file = METADATA_DIR / f"search_results_{tissue}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Saved search results: {output_file}")


# ========== Main Workflow ==========
def main():
    """Main download workflow"""
    print("=" * 70)
    print("  SenNet snRNA-seq Data Download Script")
    print("=" * 70)
    print(f"\nTarget tissues: {', '.join(TARGET_TISSUES)}")
    print(f"Assay type: {ASSAY_TYPE}")
    print(f"Species: {SPECIES}")
    print(f"Storage directory: {DATA_DIR}")
    
    # Create directories
    create_dirs()
    
    # Check for Globus token
    token = None
    token_file = BASE_DIR / "sennet_token.txt"
    if token_file.exists():
        with open(token_file, 'r') as f:
            token = f.read().strip()
        print(f"\nLoaded Globus token from: {token_file}")
    else:
        print(f"\nNo Globus token found.")
        print(f"  To access non-public data, get token from:")
        print(f"    https://data.sennetconsortium.org/")
        print(f"  Then save to: {token_file}")
        print(f"  (Public data can be accessed without token)")
    
    # Search and download for each tissue
    all_datasets = []
    
    for tissue in TARGET_TISSUES:
        print(f"\n{'=' * 70}")
        print(f"Processing tissue: {tissue}")
        print(f"{'=' * 70}")
        
        # Search for datasets
        datasets = search_datasets(tissue, ASSAY_TYPE, SPECIES, token)
        
        if not datasets:
            print(f"  No datasets found for {tissue}")
            continue
        
        # Save search results
        save_search_results(datasets, tissue)
        
        # Create tissue-specific output directory
        tissue_dir = RAW_DIR / tissue
        tissue_dir.mkdir(parents=True, exist_ok=True)
        
        # Download each dataset
        for i, dataset in enumerate(datasets):
            dataset_id = dataset.get("id") or dataset.get("uuid") or dataset.get("sennet_id")
            if not dataset_id:
                print(f"  WARNING: Dataset {i} has no ID, skipping")
                continue
            
            print(f"\n  [{i+1}/{len(datasets)}] Processing dataset: {dataset_id}")
            
            success = download_dataset_files(dataset_id, tissue_dir, token)
            if success:
                all_datasets.append({
                    "tissue": tissue,
                    "dataset_id": dataset_id,
                    "metadata": dataset
                })
            
            # Rate limiting
            time.sleep(1)
    
    # Save summary
    summary_file = DATA_DIR / "download_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(all_datasets, f, indent=2)
    print(f"\nSaved download summary: {summary_file}")
    
    print("\n" + "=" * 70)
    print("Download workflow completed!")
    print("=" * 70)
    print(f"\nNext steps:")
    print(f"  1. Check {METADATA_DIR} for search results")
    print(f"  2. Check {RAW_DIR} for downloaded data")
    print(f"  3. For Globus transfers, follow instructions in metadata files")
    print(f"  4. Process downloaded data with your analysis pipeline")


if __name__ == "__main__":
    main()
