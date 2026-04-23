import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load

from puree._predictor import PurityPredictor

warnings.warn = lambda *a, **kw: None

_PKG_DIR = Path(__file__).parent
_DATA_DIR = _PKG_DIR / "data"
_MODEL_DIR = _PKG_DIR / "models"

GENES_IDENTIFIERS_CONVERSION_TABLE_PATH = _DATA_DIR / "gene_id_conversion_table.csv"
RANKING_UNIVERSE_LIST_PATH = _DATA_DIR / "ranking_universe.csv"
PREDICTIVE_GENES_LIST_PATH = _DATA_DIR / "predictive_genes.csv"
MODEL_PATH = _MODEL_DIR / "model.joblib"
VALUES_IMPUTER_PATH = _MODEL_DIR / "median_imputer.joblib"


def main():
    parser = argparse.ArgumentParser(description="Predict tumor purity with PUREE")
    parser.add_argument("--data_path", type=str, required=True, help="Path to gene expression matrix [samples, genes]")
    parser.add_argument("--output", type=str, required=True, help="Output file path")
    parser.add_argument(
        "--gene_identifier_type", type=str, choices=["HGNC", "ENSEMBL"], default="ENSEMBL"
    )
    args = parser.parse_args()

    selected_genes_list = pd.read_csv(PREDICTIVE_GENES_LIST_PATH)["ENSEMBL_ID"]
    significantly_expressed_genes = pd.read_csv(RANKING_UNIVERSE_LIST_PATH)["ENSEMBL_ID"]
    values_imputer = load(VALUES_IMPUTER_PATH)

    print(f"Reading data from {args.data_path}")
    predictor = PurityPredictor()
    predictor.read_data(data_path=args.data_path)
    predictor.clean_data(GENES_IDENTIFIERS_CONVERSION_TABLE_PATH, significantly_expressed_genes, input_ids=args.gene_identifier_type)
    predictor.rank_normalize_data(rank_method="min")
    predictor.filter_genes(selected_genes_list)
    print("Loading data finished")

    genes_na = np.intersect1d(
        predictor.data.columns[pd.isna(predictor.data.sum(skipna=False))],
        selected_genes_list,
    )
    if len(genes_na) == predictor.data.columns.shape[0]:
        import sys
        sys.exit("ERROR: All selected genes missing (check --gene_identifier_type)")

    print("Starting imputation...")
    imputed = values_imputer.transform(predictor.data)
    predictor.data = pd.DataFrame(imputed, index=predictor.data.index, columns=predictor.data.columns)
    print("Imputation finished")

    print("Predicting...")
    predictor.predict_purities(MODEL_PATH)
    purity = predictor.purities
    purity.loc[purity.purity < 0, :] = 0
    purity.loc[purity.purity > 1, :] = 1
    print("Prediction finished")

    print(f"Saving predicted purities to {args.output}")
    purity.to_csv(args.output, sep="\t")


if __name__ == "__main__":
    main()
