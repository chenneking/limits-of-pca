# Experiment guide

To rebuild all plots, follow the [root README](../README.md). Use the table below to find the script for a particular result. Figure numbers follow the paper.

| Paper | File | What it does |
|---|---|---|
| Figs. 1–2, 6 | [analyze_replications.py](analyze_replications.py) | Fits the original PCA bases and measures preference accuracy on the adaptation benchmarks and PKU. |
| Fig. 1 | [audit_drm_replication.py](audit_drm_replication.py) | Compares PCA and random heads after excluding support examples from evaluation. |
| Fig. 2 | [run_adaptation_subspace_controls.py](run_adaptation_subspace_controls.py) | Compares the original directions with rotated, random, and sign controls. |
| Fig. 3 | [run_head_count_sweep.py](run_head_count_sweep.py) | Varies the number of candidate heads and compares same-test and held-out selection. |
| Fig. 4 | [run_identifiability_synthetic.py](run_identifiability_synthetic.py) | Measures how well PCA recovers five known factors in simulated data. |
| Fig. 4 study | [run_correlated_identifiability.py](run_correlated_identifiability.py) | Repeats the simulation across factor correlations, variance gaps, and Gaussian and non-Gaussian factors. |
| Fig. 5 | [select_helpsteer_attributes.py](select_helpsteer_attributes.py) | Reproduces the original screen that selected nine of twelve HelpSteer attributes. |
| Fig. 5 | [run_semantic_identification_controls.py](run_semantic_identification_controls.py) | Fits text baselines and evaluates the original checkpoint and preference-sign comparisons. |
| Figs. 1–2, 5, 7–9 studies | [run_basis_controls.py](run_basis_controls.py) | Compares fitted reward heads, tests attribute prediction with the corrected checkpoints, and repeats the edit analysis with in-domain PCA. |
| Fig. 5 study | [run_single_components.py](run_single_components.py) | Tests how well one component of the original 50-component basis predicts each attribute. |
| Fig. 5 study | [compare_attribute_predictions.py](compare_attribute_predictions.py) | Computes paired confidence intervals for checkpoint, sign, and single-component comparisons. |
| Fig. 6 | [run_low_supervision_pku.py](run_low_supervision_pku.py) | Varies the number of labels and scores both objectives when helpfulness and safety disagree. |
| Figs. 7–9 | [run_intervention_identification_controls.py](run_intervention_identification_controls.py) | Scores targeted rewrites and measures changes in the intended and other attributes. |
| Fig. 7 | [compare_intervention_generators.py](compare_intervention_generators.py) | Compares Sonnet and Opus rewrites for the same requests. |
| Fig. 7 | [analyze_intervention_gate_sensitivity.py](analyze_intervention_gate_sensitivity.py) | Counts how many attributes pass as the selectivity threshold changes. |
| Plotting | [render_preference_bases_paper_figures.py](render_preference_bases_paper_figures.py) | Draws adaptation, head-selection, simulation, PKU, and rewrite plots. |
| Fig. 5 | [render_corrected_semantic_figure.py](render_corrected_semantic_figure.py) | Draws the preprint plot from the corrected checkpoint predictions. |
| Fig. 5 | [render_semantic_decoding_figure.py](render_semantic_decoding_figure.py) | Draws the original submission plot. |
| Fig. 9 | [render_matched_opus_figure.py](render_matched_opus_figure.py) | Draws the Opus heatmaps on the fixed Sonnet test requests. |
| Data preparation | [extract_replication_embeddings.py](extract_replication_embeddings.py) | Extracts model representations for the training mixture, RewardBench, RPR, and PKU. |
| Data preparation | [helpsteer.py](helpsteer.py) | Loads preference pairs, style features, and attribute labels. |
| Data preparation | [extract_rationale_factors.py](extract_rationale_factors.py) | Assigns twelve attribute scores from human-written preference rationales. |
| Data preparation | [extract_rm_embeddings.py](extract_rm_embeddings.py) | Extracts reward-model representations for HelpSteer response pairs. |
| Data preparation | [extract_generic_embeddings.py](extract_generic_embeddings.py) | Extracts the Qwen and BGE baseline representations. |
| Rewrite data | [generate_counterfactuals.py](generate_counterfactuals.py) | Selects source examples and generates edits for each target attribute. |
| Rewrite data | [audit_counterfactuals.py](audit_counterfactuals.py) | Flags empty, unchanged, duplicate, and other problematic rewrites. |
| Rewrite data | [repair_counterfactuals.py](repair_counterfactuals.py) | Retries flagged edits and assembles the analyzed rewrite set. |
| Rewrite data | [extract_counterfactual_embeddings.py](extract_counterfactual_embeddings.py) | Extracts representations for each original response and its rewrite. |
