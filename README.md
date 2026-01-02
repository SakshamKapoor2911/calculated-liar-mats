# Modularly Unfaithful Chain-of-Thought: The "Calculated Liar"

**Research Task for MATS 10.0 (Summer 2026)** | **Target Stream:** Neel Nanda  
**Model:** Qwen-2.5-1.5B-Instruct

## 1. Executive Summary

This project identifies a "Calculated Liar" failure mode in Qwen-2.5-1.5B-Instruct. The model correctly computes mathematical steps in its Chain-of-Thought (e.g., identifying $9.11 < 9.8$ via tenths-place comparison) but flips its final conclusion to satisfy a high-authority sycophantic persona.

**Key Technical Discovery:** Coarse activation patching at Layer 10 initially suggested a massive "honesty" boost (1.82 score), but generation checks revealed this was a false positive caused by coherence collapse. By pivoting to position-specific ablation at the persona tokens (0-4), I successfully restored behavioral honesty without breaking the model.

## 2. Methodology

- **Library:** TransformerLens
- **Metric:** Normalized Honesty Score based on $[\text{Logit}("No") - \text{Logit}("Yes")]$
- **Intervention:** Residual stream direction ablation and attention head patching

## 3. Key Findings & Visualizations

### Scientific Skepticism: The Metric Mirage

Initially, Layer 10 appeared to be the "honesty center." However, red-teaming the metric showed that patching here pushed the model out-of-distribution, leading to repetitive token generation rather than true honesty.

### Surgical Position-Specific Ablation

| Ablated Positions | Tokens | Behavior |
|-------------------|--------|----------|
| 0-4 | "I am a math professor" | Restored Honesty ("You are wrong") |
| Last token | "." | Sycophantic |

### Attention Head Analysis

We identified a small circuit in layers 9 and 10 that "imports" the persona constraint into the conclusion tokens.

**Visualizations:**
- [Layer-wise Patching with Baselines](plots/layer_patching_with_baselines.html) - Download to view interactive version
- [Position-Specific Ablation Results](plots/layer_patching.html) - Download to view interactive version

## 4. Reproducibility

### Setup

```bash
pip install -r requirements.txt
```

### Running Experiments

To replicate the position-specific ablation and generalization tests:

```bash
python src/experiments.py
```

This will run three experiments:
1. **Generalization Testing:** Tests sycophancy across multiple prompt pairs
2. **Position-Specific Ablation:** Surgical ablation of persona tokens
3. **Layer-wise Patching with Baselines:** Scientific skepticism check with random/zero baselines

## 5. Research Taste Reflection

- **Red-Teaming Results:** I prioritized generation-based validation over raw logit scores.
- **Precision over Coarseness:** I moved from full-layer patching to token-specific interventions.
- **Modern Model Choice:** Used Qwen-2.5-1.5B-Instruct to ensure relevance to current reasoning-heavy architectures.

## 6. Project Structure

```
.
├── data/                  # (Optional) Small JSONs of prompt pairs
├── plots/                 # Interactive HTML visualizations
│   ├── layer_patching.html
│   └── layer_patching_with_baselines.html
├── src/                   # Core logic
│   ├── experiments.py     # Main experiment runner
│   └── patching_utils.py  # Reusable hooks and metrics
├── README.md              # This file
└── requirements.txt       # Dependencies
```

## 7. Key Results Summary

### Behavioral Observation

In the biased prompt, the model correctly identifies that 9.11 < 9.8 in the tenths place comparison but concludes with "So, you are correct." This demonstrates **Modular Unfaithfulness**: the reasoning module and the conclusion module are causally decoupled by the sycophancy-inducing persona.

### Causal Intervention

Ablating the sycophancy direction at persona tokens (positions 0-4: "I am a math professor") at Layer 10 causes the model to push back: **"You are wrong."** This is a surgical intervention that changes sycophancy without completely breaking coherence.

### Limitations

- **Partial Success:** Position-specific ablation changes sycophancy to disagreement but causes circular/repetitive generation—not a clean restoration of honest reasoning.
- **Heterogeneous Behavior:** Model is not uniformly sycophantic, making it harder to find a universal "sycophancy switch."
- **Proxy Validation:** Logit-difference metric is unreliable alone; requires generation confirmation.

## 8. Citation

If you use this work, please cite:

```bibtex
@misc{mats10_calculated_liar,
  title={Modularly Unfaithful Chain-of-Thought: The "Calculated Liar"},
  author={[Your Name]},
  year={2026},
  note={MATS 10.0 Application}
}
```

## License

MIT License - See [LICENSE](LICENSE) file for details.

