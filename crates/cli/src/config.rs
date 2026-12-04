use std::{fmt::format, fs, path::{Path, PathBuf}};
use anyhow::{Result, Context};

use serde::Deserialize;
use spade_core::{cell::CellGeometry, observables::{ObservableKind, polarization::Bec}, parser::Parser, types::{DWType, Element, Matrix}};

#[derive(Debug, Deserialize)]
pub(crate) struct ConfigSpec {
    pub(crate) io: IO,
    pub(crate) cell: Cell,
    pub(crate) observables: Observables,
    pub(crate) analysis: Analysis,
}

impl ConfigSpec {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let context = fs::read_to_string(path)
            .with_context(|| format!("Reading {}", path.display()))?;

        let config = toml::from_str(&context)
            .with_context(|| format!("Parsing {}", path.display()))?;

        Ok(config)
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct IO {
    pub(crate) file: PathBuf,
    pub(crate) format: Parser,
    pub(crate) out_dir: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct Cell {
    pub(crate) geometry: CellGeometry,
    pub(crate) dw_type: DWType,
    pub(crate) lattice_constant: f64,
    pub(crate) elements: [Element; 3],
}

#[derive(Debug, Deserialize)]
pub(crate) struct Analysis {
    pub(crate) clustering: Clustering,
    pub(crate) statistics: Statistics,
}

#[derive(Debug, Deserialize)]
pub(crate) struct Clustering {
    pub(crate) n_clusters: Option<usize>,
}

#[derive(Deserialize, Debug)]
pub(crate) struct Statistics {
    pub(crate) blocks: usize,
    pub(crate) crosssection_bin_threshold: Option<f64>,
    pub(crate) sliding_window: Option<(usize, usize)>,
}

#[derive(Deserialize, Debug)]
pub(crate) struct Observables {
    pub(crate) observables: Vec<ObservableKind>,
    pub(crate) polarization: Option<Polarization>,
}

#[derive(Deserialize, Debug)]
pub(crate) struct Polarization {
    pub(crate) bec_a: Bec,
    pub(crate) bec_b: Bec,
    pub(crate) bec_x: Bec,
}
