#!/bin/bash
# push the notebooks; run heal/dense only after both expert notebooks have finished
set -e
cd "$(dirname "$0")"
kaggle kernels push -p e2d-experts-01
kaggle kernels push -p e2d-experts-23
# kaggle kernels push -p e2d-heal
# kaggle kernels push -p e2d-dense
# status:  kaggle kernels status <user>/<name>   outputs:  kaggle kernels output <user>/<name> -p out/
