"""Path configuration for the pipeline.

Every stage takes a `Paths` object. No module builds paths from the working directory,
so the pipeline can run from anywhere and write to any output root (for example /tmp).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent

STAGES = ["clean", "eda", "features", "model"]

# upstream tables read by a later stage -> the stage that writes them
PRODUCERS = {
    "data/processed/clean_monthly.parquet": "clean",
    "data/processed/sku_master_clean.parquet": "clean",
    "data/processed/macro_clean.parquet": "clean",
    "data/processed/events_clean.parquet": "clean",
    "data/processed/events_monthly.parquet": "clean",
    "data/processed/series_profile.parquet": "eda",
    "reports/eda/macro_best_lag.csv": "eda",
    "reports/eda/launch_curves.csv": "eda",
    "data/processed/features_train.parquet": "features",
    "data/processed/features_test.parquet": "features",
    "data/processed/features_pc_uplift.parquet": "features",
    "data/processed/cold_start_base.csv": "features",
    "reports/features/feature_dictionary.csv": "features",
}


@dataclass(frozen=True)
class Paths:
    """Input and output folders.

    raw_dir: the raw competition CSVs (default <root>/student_data).
    out_root: where data/processed, reports and outputs are written (default the workspace root).
    inputs_root: where a stage reads upstream tables (data/processed, reports/eda, reports/features) that
        were not produced in the same run. Defaults to out_root, so a full run reads what it just wrote.
    produced: the stages that already finished in the current run. `upstream` reads a table from
        out_root when its producer stage (PRODUCERS) is in this set, and from inputs_root otherwise.
    """

    raw_dir: Path = ROOT / "student_data"
    out_root: Path = ROOT
    inputs_root: Optional[Path] = None
    produced: frozenset = frozenset()

    @classmethod
    def build(cls, raw_dir=None, out_root=None, inputs_root=None):
        """Resolve optional strings or paths to absolute paths, using the defaults for None."""
        return cls(
            raw_dir=Path(raw_dir).expanduser().resolve() if raw_dir else ROOT / "student_data",
            out_root=Path(out_root).expanduser().resolve() if out_root else ROOT,
            inputs_root=Path(inputs_root).expanduser().resolve() if inputs_root else None,
        )

    # outputs
    @property
    def data_processed(self) -> Path:
        return self.out_root / "data" / "processed"

    @property
    def reports(self) -> Path:
        return self.out_root / "reports"

    @property
    def reports_cleaning(self) -> Path:
        return self.reports / "cleaning"

    @property
    def reports_eda(self) -> Path:
        return self.reports / "eda"

    @property
    def reports_features(self) -> Path:
        return self.reports / "features"

    @property
    def reports_modeling(self) -> Path:
        return self.reports / "modeling"

    @property
    def outputs(self) -> Path:
        return self.out_root / "outputs"

    @property
    def data_quality_json(self) -> Path:
        return self.reports / "data_quality.json"

    @property
    def data_quality_checks_csv(self) -> Path:
        return self.reports / "data_quality_checks.csv"

    @property
    def manifest_json(self) -> Path:
        return self.outputs / "pipeline_manifest.json"

    @property
    def runs(self) -> Path:
        return self.outputs / "runs"

    # upstream inputs
    @property
    def input_root(self) -> Path:
        return self.inputs_root if self.inputs_root is not None else self.out_root

    def upstream(self, rel: str) -> Path:
        """Path of an upstream table such as "data/processed/clean_monthly.parquet".

        out_root if the stage that writes it ran earlier in this run (or no inputs_root is set),
        inputs_root otherwise.
        """
        if rel not in PRODUCERS:
            raise KeyError(f"{rel} is not a known upstream table (config.PRODUCERS)")
        return (self.out_root if PRODUCERS[rel] in self.produced else self.input_root) / rel

    def raw(self, filename: str) -> Path:
        return self.raw_dir / filename
