# J-Lens as Autointerp Eval

**Submitted to [Mechanistic Interpretability Hackathon 5: Autointerp](https://itch.io/jam/mechanistic-interpretability-hackathon-5) (November 2026) — by `@aayushk1405`**

### Overview
Standard automated interpretability (autointerp) pipelines rely on an external LLM judge to score how well a natural-language explanation matches a Sparse Autoencoder (SAE) feature. This project tests an internal, model-grounded alternative using the **Jacobian Lens (J-Lens)**.

Instead of asking an external LLM, we perturb the residual stream at Layer 6 of **GPT-2 Small** in a feature's normalized SAE decoder direction ($h_L \pm \varepsilon d$) and measure which output tokens shift most via finite differences. If the top J-Lens tokens align semantically with the feature's Neuronpedia explanation, the explanation is faithful to the model's downstream computation.

### Setup & Key Findings
* **Model & SAE:** GPT-2 Small (`blocks.6.hook_resid_pre`, `gpt2-small-res-jb` via `SAELens`)
* **Evaluation Scope:** 25 active SAE features evaluated across 80 diverse prompts, compared against a context-free **Logit Lens** baseline and a **Random Control** (mismatched feature explanations).
* **Results:**
  * **Statistically significant signal over random:** J-Lens achieves a mean embedding match score of **0.305 ± 0.029** vs. **0.271 ± 0.018** for the random baseline (paired t-test: **t = 6.039, p < 0.0001**), outperforming random on **21/25** features.
  * **Context-sensitive readouts:** Shows moderate positive correlation with Logit Lens (**r = 0.411, p = 0.041**), while surfacing contextually relevant tokens on features where context-free unembedding fails.

### Plots
![J-Lens vs Logit Lens vs Random](jlens_results.png)
![Feature Deep-Dive](feature_deepdive.png)

### Limitations & Next Steps
* Replace finite-difference approximation ($\varepsilon = 10^{-3}$) with exact Jacobian-vector products via `torch.autograd.functional.jvp`.
* Benchmark J-Lens scores directly against Neuronpedia's existing LLM-judge ratings to detect false-positive explanations.
