import json
import os
import numpy as np
from astroquery.vizier import Vizier

def fetch_eb_targets():
    print("Querying VizieR for the Villanova TESS Eclipsing Binary Catalog (J/ApJS/258/16)...")
    
    # Configure VizieR query (with fallback mirror if primary CDS endpoint returns HTTP error)
    for server in [Vizier.VIZIER_SERVER, 'vizier.cfa.harvard.edu']:
        try:
            v = Vizier(columns=['TIC', 'Per', 'BJD0', 'Morph'], vizier_server=server)
            v.ROW_LIMIT = 300
            catalogs = v.get_catalogs('J/ApJS/258/16')
            if len(catalogs) > 0:
                break
        except Exception as exc:
            print(f"VizieR query failed on {server}: {exc}")
            catalogs = []
    if len(catalogs) == 0:
        print("Failed to fetch catalog from VizieR.")
        return
        
    table = catalogs[0]
    print(f"Found {len(table)} Eclipsing Binaries!")
    
    targets = {}
    
    for row in table:
        # Format TIC correctly
        tic_id = str(row['TIC']).zfill(10) # Ensure 10-digit TIC
        target_id = f"TIC {tic_id}"
        
        period = row['Per']
        epoch_bjd = row['BJD0']
        
        # VizieR J/ApJS/258/16 (Villanova TESS EB catalog) reports BJD0 already in BTJD (~1324-1610).
        # Guard against double subtraction: only convert BJD -> BTJD if value is full BJD (> 2400000).
        if not np.ma.is_masked(period) and not np.ma.is_masked(epoch_bjd):
            epoch_val = float(epoch_bjd)
            epoch_btjd = epoch_val - 2457000.0 if epoch_val > 2400000.0 else epoch_val
            assert epoch_btjd > 0.0, f"Invalid non-positive BTJD epoch {epoch_btjd} for {target_id}"
            targets[target_id] = {
                'label': 2, # 2 = Eclipsing Binary
                'period': float(period),
                'epoch': float(epoch_btjd),
                'planet_name': "Eclipsing Binary"
            }
                
    save_dir = os.path.join('data')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'tess_eb_targets.json')
    
    with open(save_path, 'w') as f:
        json.dump(targets, f, indent=4)
        
    print(f"\nSuccessfully saved {len(targets)} unique EB target stars to {save_path}")

if __name__ == "__main__":
    fetch_eb_targets()
