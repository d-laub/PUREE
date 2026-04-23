from pathlib import Path

from puree._predictor import PurityPredictor

__all__ = ["PurityPredictor", "predict_purity"]

_PKG_DIR = Path(__file__).parent


def predict_purity(df: "pd.DataFrame", gene_id_type: str = "ENSEMBL") -> "pd.Series":
    """Predict tumor purity from a TPM DataFrame (samples × genes).

    Args:
        df: samples as rows, ENSEMBL IDs (no version suffix) or HGNC symbols as columns.
        gene_id_type: "ENSEMBL" or "HGNC".

    Returns:
        pd.Series of float purity per sample, indexed by df.index, clipped to [0, 1].
    """
    import pandas as pd
    from joblib import load

    _data = _PKG_DIR / "data"
    _models = _PKG_DIR / "models"

    selected_genes = pd.read_csv(_data / "predictive_genes.csv")["ENSEMBL_ID"]
    universe = pd.read_csv(_data / "ranking_universe.csv")["ENSEMBL_ID"]
    imputer = load(_models / "median_imputer.joblib")

    predictor = PurityPredictor()
    predictor.data = df.copy()
    predictor.clean_data(_data / "gene_id_conversion_table.csv", universe, input_ids=gene_id_type)
    predictor.rank_normalize_data(rank_method="min")
    predictor.filter_genes(selected_genes)

    imputed = imputer.transform(predictor.data)
    predictor.data = pd.DataFrame(imputed, index=predictor.data.index, columns=predictor.data.columns)

    predictor.predict_purities(_models / "model.joblib")
    return predictor.purities["purity"].clip(0, 1)
