use crate::{commands::analyze::BinnedObservableResult, config::ConfigSpec};
use anyhow::{Result, Error};
use spade_core::statistics::averaging::block_average;

pub(super) fn block_averages(
    frame_observables: Vec<Vec<BinnedObservableResult>>,
    spec: &ConfigSpec,
) -> Result<Vec<BinnedObservableResult>> {

    let n_observables = spec.observables.observables.len();
    let n_blocks = spec.analysis.statistics.blocks;
    let n_frames = frame_observables.len();

    anyhow::ensure!(n_blocks > 0, "Number of blocks must be positive");
    anyhow::ensure!(n_frames > 0, "No frames to average");
    anyhow::ensure!(
        n_frames % n_blocks == 0,
        "Number of frames ({n_frames}) must be divisible by number of blocks ({n_blocks})"
    );

    let mut grouped_by_obs: Vec<Vec<BinnedObservableResult>> =
        (0..n_observables)
            .map(|_| Vec::with_capacity(n_frames))
            .collect();

    for (frame_id, frame) in frame_observables.into_iter().enumerate() {
        anyhow::ensure!(
            frame.len() == n_observables,
            "Frame {frame_id}: expected {n_observables} observables, got {}",
            frame.len()
        );

        for (obs_id, obs) in frame.into_iter().enumerate() {
            grouped_by_obs[obs_id].push(obs);
        }
    }

    let mut results = Vec::with_capacity(grouped_by_obs.len());

    for group in grouped_by_obs {
        let averaged = match group.first() {
            Some(BinnedObservableResult::OP(_)) => {
                let profiles = group
                    .into_iter()
                    .map(|obs| match obs {
                        BinnedObservableResult::OP(profile) => Ok(profile),
                        _ => anyhow::bail!("Mixed observable types"),
                    })
                    .collect::<Result<Vec<_>>>()?;

                BinnedObservableResult::OP(
                    block_average(&profiles, n_blocks)?
                )
            }

            Some(BinnedObservableResult::Polarization(_)) => {
                let profiles = group
                    .into_iter()
                    .map(|obs| match obs {
                        BinnedObservableResult::Polarization(profile) => Ok(profile),
                        _ => anyhow::bail!("Mixed observable types"),
                    })
                    .collect::<Result<Vec<_>>>()?;

                BinnedObservableResult::Polarization(
                    block_average(&profiles, n_blocks)?
                )
            }

            None => anyhow::bail!("No frames for observable"),
        };

        results.push(averaged);
    }

    Ok(results)
}
