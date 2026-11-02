"""CLI Entry Point: Build Pure Empirical LNP Data Bundle (`data/processed/empirical_bundle.pkl`).

Loads `data/raw/LNP_ATLAS.csv` and `data/raw/LNPDB.csv`, computes empirical molar ratio quantiles,
route & mixing-method distributions, univariate Spearman correlations, Tree-SHAP feature attributions
on non-null measured endpoints, and screens existing formulations potentially suited for subcutaneous (SC)
administration.
"""
from src.sc_tce_platform.empirical_analysis import save_empirical_bundle


def main():
    bundle = save_empirical_bundle(
        output_path="data/processed/empirical_bundle.pkl",
        raw_dir="data/raw",
    )
    print("=" * 80)
    print(f"1. EMPIRICAL QUANTILES (LNP_ATLAS + LNPDB + WITTEN, n = {len(bundle['df_empirical_space']):,} real in vivo 4-comp mRNA records)")
    print("=" * 80)
    print(bundle["df_quantiles"].to_string(index=False))

    print("\n" + "=" * 80)
    print("2. ROUTE OF ADMINISTRATION MEASURED STATS (LNP_ATLAS)")
    print("=" * 80)
    print(bundle["df_route_stats"].to_string(index=False))

    print("\n" + "=" * 80)
    print("3. SHAP EMPIRICAL PATTERN MINING METRICS (20% Hold-Out on Non-Null Rows)")
    print("=" * 80)
    print(bundle["empirical_metrics_df"].to_string(index=False))

    print("\n" + "=" * 80)
    print(f"4. EMPIRICAL SC CANDIDATE FORMULATIONS SCREENED FROM LNP_ATLAS (n = {len(bundle['df_sc_candidates_atlas'])})")
    print("=" * 80)
    cols = ["record_id", "route", "ionizable_lipid", "helper_lipid", "peg_lipid", "molar_ratio_str", "size_nm_obs", "pdi_obs", "ee_pct_obs", "publication_id"]
    print(bundle["df_sc_candidates_atlas"][cols].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
