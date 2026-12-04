use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{ensure, Result};
use spade_core::{
    observables::{BinnedObservable, Observable},
    types::AsVector,
};

use crate::{commands::analyze::BinnedObservableResult, config::ConfigSpec};

pub(super) fn save_results(
    results: &[BinnedObservableResult],
    spec: &ConfigSpec,
) -> Result<()> {
    let out_dir = spec
        .io
        .out_dir
        .as_deref()
        .unwrap_or(Path::new("res"));

    std::fs::create_dir_all(out_dir)?;

    for result in results {
        match result {
            BinnedObservableResult::OP(profile) => {
                write_profile(&out_dir.join("op.csv"), profile)?;
            }

            BinnedObservableResult::Polarization(profile) => {
                write_profile(&out_dir.join("polarization.csv"), profile)?;
            }
        }
    }

    Ok(())
}

fn write_profile<Obs: AsVector + Observable>(
    path: &Path,
    profile: &BinnedObservable<Obs>,
) -> Result<()> {
    ensure!(
        profile.bins.len() == profile.observable.len(),
        "Bins and observables have different lengths"
    );

    let mut writer = BufWriter::new(File::create(path)?);

    writeln!(writer, "x_angstrom,value_x,value_y,value_z")?;

    for (x, obs) in profile.bins.iter().zip(&profile.observable) {
        let v = obs.as_vector();

        writeln!(
            writer,
            "{},{},{},{}",
            x, v.x, v.y, v.z
        )?;
    }

    writer.flush()?;
    Ok(())
}

