"""
KAGGLE ACCOUNT 3: PHASE 2 KD ABLATION - CELL 1
Setup & Clone
"""

import os
import subprocess

os.chdir('/kaggle/working')

# Clone repo
subprocess.run(['git', 'clone', 'https://github.com/YOUR_REPO/fed-edge-crop.git'], 
               capture_output=True)
os.chdir('/kaggle/working/fed-edge-crop')

# Install dependencies
subprocess.run(['pip', 'install', '-q', '-r', 'requirements.txt'], 
               capture_output=True)

print("✅ Setup complete - Account 3 (Phase 2)")
