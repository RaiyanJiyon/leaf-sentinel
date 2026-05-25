"""
KAGGLE ACCOUNT 2: PHASE 1 CONTINUATION
Complete remaining federated experiments (Methods 2-7, all 3 seeds)
"""

# Cell 1: Setup & Clone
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

print("✅ Setup complete - Account 2")
