#!/bin/bash
set -e
cd "$(dirname "$0")"
pip install -r requirements_try1.txt
python -c "import torch, torchgeo, lightning, rasterio; print('GPU available:', torch.cuda.is_available())"
