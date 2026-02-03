Roadmap and design notes

Goals:
- Build end-to-end platform for LNP formulation optimization for in vivo mRNA delivery (CAR-T, CAR-DC, vaccines).

Phases:
1. Data ingestion & labeling (papers, patents, databases)
2. Feature engineering (RDKit descriptors, lipid fingerprints, NP physchem)
3. Surrogate modeling (multi-output regression)
4. Multi-objective BO + Pareto frontier extraction
5. Active learning loop with wet-lab/ simulation integration
6. Seed prior extraction from Moderna/Acuitas/Arbutus patents (legal review required)

Next actions:
- Add parsers for patent PDFs and PubMed API integration
- Implement robust BoTorch multi-objective pipeline and calibration
- Add experiment management and tracking (MLflow, Weights & Biases)
