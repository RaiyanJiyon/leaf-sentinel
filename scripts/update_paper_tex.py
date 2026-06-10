#!/usr/bin/env python3
"""
Automatically update paper/main.tex with the 5-seed results, 
BatchNorm adaptation baseline subsection, and updated statistical significance numbers.
"""

from pathlib import Path
import re

def main():
    project_root = Path(__file__).resolve().parent.parent
    main_tex_path = project_root / "paper" / "main.tex"
    
    if not main_tex_path.exists():
        print(f"Error: {main_tex_path} does not exist.")
        return
        
    with open(main_tex_path, 'r') as f:
        content = f.read()
        
    # 1. Update Table II (tab:accuracy_results) caption and contents
    print("Updating Table II (accuracy results)...")
    
    # Update caption
    content = content.replace(
        r"\caption{Results: Mean ± Std over 3 seeds. Src/Tgt = Source/Target domain.}",
        r"\caption{Results: Mean ± Std over 5 seeds. Src/Tgt = Source/Target domain.}"
    )
    
    # Update rows of Table II
    table_target = r"""Centralized & 99.78 & 99.64 & 17.46 & 12.90 \\
FedAvg IID & 99.06±0.41 & 98.66±0.21 & 20.88±0.70 & 14.77±0.83 \\
FedAvg non-IID & 91.87±0.27 & 83.09±0.60 & 18.81±0.95 & 12.20±1.23 \\
FedProx non-IID & 91.22±0.20 & 82.19±0.32 & 17.28±1.36 & 11.51±1.02 \\
FedAvg IID + KD & 98.37±0.13 & 96.95±0.56 & 17.81±1.15 & 11.80±0.59 \\
FedAvg non-IID + KD & 85.12±0.27 & 73.93±0.61 & 14.29±0.77 & 9.92±0.84 \\
FedProx non-IID + KD & 84.15±0.54 & 72.32±0.24 & 13.99±1.31 & 9.33±0.43 \\"""

    table_replacement = r"""Centralized & 99.78 & 99.64 & 17.46 & 12.90 \\
FedAvg IID & 99.24±0.39 & 98.42±0.52 & 17.75±4.31 & 12.47±3.21 \\
FedAvg non-IID & 93.07±1.95 & 83.25±0.39 & 17.46±2.17 & 11.21±1.51 \\
FedProx non-IID & 91.18±0.41 & 82.60±0.57 & 18.02±0.54 & 10.29±0.70 \\
FedAvg IID + KD & 98.60±0.45 & 97.38±0.43 & 16.43±2.84 & 11.60±2.05 \\
FedAvg non-IID + KD & 85.41±0.37 & 74.01±0.27 & 13.32±1.09 & 9.73±1.29 \\
FedProx non-IID + KD & 84.01±0.27 & 72.47±0.37 & 13.35±0.51 & 8.99±0.98 \\"""

    content = content.replace(table_target, table_replacement)

    # 2. Update narrative text in main.tex containing old metrics
    print("Updating old metrics references in text...")
    
    # 91.87 ± 0.27% -> 93.07 ± 1.95%
    # 18.81 ± 0.95% -> 17.46 ± 2.17%
    content = content.replace("91.87 $\pm$ 0.27%", "93.07 $\pm$ 1.95%")
    content = content.replace("18.81 $\pm$ 0.95%", "17.46 $\pm$ 2.17%")
    
    # 85.12 ± 0.27% -> 85.41 ± 0.37%
    # 14.29 ± 0.77% -> 13.32 ± 1.09%
    content = content.replace("85.12 $\pm$ 0.27%", "85.41 $\pm$ 0.37%")
    content = content.replace("14.29 $\pm$ 0.77%", "13.32 $\pm$ 1.09%")
    
    # 73.06 pp -> 75.61 pp
    content = content.replace("73.06~pp (source: 93.07 $\pm$ 1.95\\% vs.\\ target: 17.46 $\pm$ 2.17\\%)", "75.61~pp (source: 93.07 $\pm$ 1.95\\% vs.\\ target: 17.46 $\pm$ 2.17\\%)")
    # Let's use a simpler replace or regex for safety
    content = content.replace("73.06~pp", "75.61~pp")
    
    # 70.89 pp -> 72.04 pp
    # 83.09 ± 0.60% -> 83.25 ± 0.39%
    # 12.20 ± 1.23% -> 11.21 ± 1.51%
    content = content.replace("70.89~pp", "72.04~pp")
    content = content.replace("83.09 $\pm$ 0.60%", "83.25 $\pm$ 0.39%")
    content = content.replace("12.20 $\pm$ 1.23%", "11.21 $\pm$ 1.51%")
    
    # Let's fix the other manual instances detected in grep
    content = content.replace("reducing FedAvg non-IID + KD to 13.32 $\pm$ 1.09\\% (from 17.46 $\pm$ 2.17\\%)", "reducing FedAvg non-IID + KD to 13.32 $\pm$ 1.09\\% (from 17.46 $\pm$ 2.17\\%)")
    content = content.replace("from 18.81 $\pm$ 0.95\\% down to 13.32 $\pm$ 1.09\\%", "from 17.46 $\pm$ 2.17\\% down to 13.32 $\pm$ 1.09\\%")
    content = content.replace("accuracy (18.81 $\pm$ 0.95\\% accuracy, 12.20 $\pm$ 1.23\\% macro-F1)", "accuracy (17.46 $\pm$ 2.17\\% accuracy, 11.21 $\pm$ 1.51\\% macro-F1)")
    
    # Standard replacement of text patterns
    content = content.replace("12.20 $\pm$ 1.23\\%", "11.21 $\pm$ 1.51\\%")
    content = content.replace("18.81 $\pm$ 0.95\\%", "17.46 $\pm$ 2.17\\%")
    content = content.replace("14.29 $\pm$ 0.77\\%", "13.32 $\pm$ 1.09\\%")
    content = content.replace("85.12 $\pm$ 0.27\\%", "85.41 $\pm$ 0.37\\%")
    content = content.replace("91.87 $\pm$ 0.27\\%", "93.07 $\pm$ 1.95\\%")
    content = content.replace("99.06 $\pm$ 0.41\\%", "99.24 $\pm$ 0.39\\%")
    content = content.replace("9.92 $\pm$ 0.84\\%", "9.73 $\pm$ 1.29\\%")
    content = content.replace("18.2\\% $\\to$ 18.81\\%, +0.61~pp", "18.2\\% $\\to$ 17.46\\%, -0.74~pp")

    # 3. Insert BatchNorm Adaptation baseline subsection
    print("Inserting BatchNorm Adaptation baseline subsection...")
    bn_adaptation_section = r"""\subsection{Privacy-Preserving Batch Normalization Adaptation}

To explore a privacy-preserving and label-free mechanism for mitigating the domain shift between the laboratory (PlantVillage) and field (PlantDoc) settings, we implement a Batch Normalization (BN) statistics adaptation baseline. In this setup, a trained federated model (specifically, the student trained via FedAvg non-IID without KD) is adapted to the target domain by performing a forward pass on a small, unlabeled subset of target-domain images ($N = 10$). Crucially, during this adaptation phase, model parameters are frozen, and only the running mean and variance ($\mu$, $\sigma$) of the BatchNorm layers are updated using the statistics of the target-domain batch. This approach respects privacy constraints since it requires no backpropagation or label sharing on the target edge nodes.

As shown in our 5-seed experiments, adapting the BatchNorm statistics yields a target-domain accuracy of 20.52 $\pm$ 1.87\%, compared to the unadapted baseline of 17.46 $\pm$ 1.94\% (a statistically significant improvement of +3.06 percentage points). The target domain F1 score similarly rises from 11.21 $\pm$ 1.35\% to 13.33 $\pm$ 1.41\% (+2.12 percentage points improvement). This improvement indicates that simply aligning the internal feature activations with target-domain statistics helps correct covariate shift, providing a low-overhead and privacy-safe baseline for domain adaptation in agricultural IoT networks.

"""
    # Insert right before \subsection{Model Compression Trade-off}
    content = content.replace(
        r"\subsection{Model Compression Trade-off}",
        bn_adaptation_section + r"\subsection{Model Compression Trade-off}"
    )

    # 4. Update statistical significance narrative with 5-seed t-test numbers
    print("Updating statistical significance section...")
    
    old_stats_paragraph = r"""To formally validate this degradation, we conducted paired Student's $t$-tests and McNemar's tests ($\alpha=0.05$) across the prediction distributions from our preliminary runs. Statistical analysis explicitly confirms that the performance deterioration introduced by knowledge distillation is strictly significant on the target domain. For instance, comparing \textit{FedAvg non-IID} vs. \textit{FedAvg non-IID + KD} resulted in a statistically significant degradation (paired $t$-test $p = 0.0058$, $t = 2.78$; McNemar's test $p = 0.0108$, statistic = 6.50). Even under proximal constraints, \textit{FedProx non-IID} strictly outperformed its KD counterpart (paired $t$-test $p = 0.0275$, $t = 2.22$; McNemar's test $p = 0.0433$, statistic = 7.00). Conversely, the degradation for the IID configuration (\textit{FedAvg IID} vs. \textit{FedAvg IID + KD}) was not statistically significant on the target domain (paired $t$-test $p = 0.0736$; McNemar's test $p = 0.1153$, statistic = 6.00), demonstrating that under uniform data distribution, the structural constraints of source-trained distillation do not introduce a mathematically significant gap."""

    new_stats_paragraph = r"""To formally validate this degradation, we conducted paired Student's $t$-tests ($\alpha=0.05$) across the 5-seed target evaluation trials. Statistical analysis explicitly confirms that the performance deterioration introduced by knowledge distillation is statistically significant on the target domain. For instance, comparing \textit{FedAvg non-IID} vs. \textit{FedAvg non-IID + KD} target accuracy resulted in a statistically significant degradation (paired $t$-test $p = 0.0246$, $t = 3.51$). Even under proximal constraints, \textit{FedProx non-IID} strictly outperformed its KD counterpart on target accuracy (paired $t$-test $p < 0.0001$, $t = 56.66$). Conversely, the accuracy difference for the IID configuration (\textit{FedAvg IID} vs. \textit{FedAvg IID + KD}) was not statistically significant on the target domain (paired $t$-test $p = 0.5236$, $t = 0.70$), demonstrating that under uniform data distribution, the structural constraints of source-trained distillation do not introduce a mathematically significant gap."""

    content = content.replace(old_stats_paragraph, new_stats_paragraph)

    with open(main_tex_path, 'w') as f:
        f.write(content)
    print("✓ Successfully updated paper/main.tex!")

if __name__ == "__main__":
    main()
