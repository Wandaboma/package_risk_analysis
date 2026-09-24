#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd

def find_crate_dependencies(crate_name: str):
    """
    Find all dependencies of a specified crate by name.

    Args:
        crate_name: Name of the crate to query (e.g., 'windows-link')

    Returns:
        DataFrame with dependency information
    """
    print(f"\n{'='*60}")
    print(f"Finding dependencies of crate: {crate_name}")
    print(f"{'='*60}\n")

    # Load data
    print("Loading data...")
    crates = pd.read_csv('data-new/crates.csv', usecols=['id', 'name'])
    versions = pd.read_csv('data-new/versions.csv', usecols=['id', 'crate_id'], dtype={'id': int, 'crate_id': int})
    deps = pd.read_csv('data-new/dependencies.csv', low_memory=False)

    # 1. Find crate_id
    matches = crates[crates['name'] == crate_name]
    if len(matches) == 0:
        print(f"ERROR: Crate '{crate_name}' not found!")
        return None
    if len(matches) > 1:
        print(f"ERROR: Multiple matches for '{crate_name}'")
        return None

    crate_id = int(matches['id'].iloc[0])
    print(f"Crate ID: {crate_id}")

    # Build version mappings for later dependency/dependent analysis
    version_to_crate = dict(zip(versions['id'].astype(int), versions['crate_id'].astype(int)))
    latest_versions = versions.sort_values(['crate_id', 'id']).groupby('crate_id').tail(1)
    latest_version_ids = set(latest_versions['id'].astype(int).tolist())

    # 2. Find latest version
    crate_versions = versions[versions['crate_id'] == crate_id]
    if len(crate_versions) == 0:
        print(f"ERROR: No versions found for crate_id {crate_id}")
        return None

    latest_vid = int(crate_versions.sort_values('id')['id'].iloc[-1])
    print(f"Latest version ID: {latest_vid}")

    # 3. Get dependents (who depends on this crate)
    # All historical dependents across all versions
    dep_rows_all = deps[deps['crate_id'] == crate_id].copy()
    dependents_all = dep_rows_all['version_id'].map(version_to_crate).dropna().astype(int).nunique()

    # Dependents from latest versions only, regular dependencies only (kind == 0)
    dep_rows_latest_regular = deps[
        (deps['crate_id'] == crate_id)
        & (deps['kind'].astype(str) == '0')
        & (deps['version_id'].isin(latest_version_ids))
    ].copy()
    dependents_latest_regular = (
        dep_rows_latest_regular['version_id']
        .map(version_to_crate)
        .dropna()
        .astype(int)
        .nunique()
    )

    print(f"Dependents (all versions, all kinds): {dependents_all}")
    print(f"Dependents (latest versions, regular only): {dependents_latest_regular}")

    # 4. Get dependencies
    my_deps = deps[deps['version_id'] == latest_vid].copy()

    if len(my_deps) == 0:
        print(f"This crate has NO dependencies.\n")
        return my_deps

    # 5. Join with crate names to see package names
    my_deps = my_deps.merge(
        crates.rename(columns={'id': 'crate_id', 'name': 'dep_name'}),
        on='crate_id',
        how='left'
    )

    # Select and display relevant columns
    result = my_deps[['dep_name', 'crate_id', 'kind', 'req', 'optional', 'features']].copy()
    result = result.sort_values('dep_name')

    print(f"\nFound {len(result)} dependencies:\n")
    print(result.to_string(index=False))

    # Summary by kind
    print(f"\n{'-'*60}")
    print("Dependency types:")
    kind_map = {0: 'Regular', 1: 'Dev', 2: 'Build', 3: 'Optional'}
    for kind in sorted(result['kind'].unique()):
        count = len(result[result['kind'] == kind])
        kind_name = kind_map.get(kind, 'Unknown')
        print(f"  {kind_name:10} ({kind}): {count}")

    print(f"\n{'='*60}\n")
    return result


if __name__ == "__main__":
    # Example: find dependencies of windows-link
    # find_crate_dependencies('windows-link')

    # You can also query other crates:
    find_crate_dependencies('serde')
    # find_crate_dependencies('tokio')