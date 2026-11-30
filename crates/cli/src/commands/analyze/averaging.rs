use crate::{commands::analyze::BinnedObservableResult, config::ConfigSpec};
use anyhow::{Result, Error};
use spade_core::statistics::averaging::block_average;

pub(super) fn block_averages(
    frame_observables: Vec<Vec<BinnedObservableResult>>,
    spec: &ConfigSpec,
) -> Result<Vec<BinnedObservableResult>> {

    let n_blocks = spec.observables.observables.len();
    
    let mut grouped_by_obs: Vec<Vec<BinnedObservableResult>> = 
        (0..n_blocks).into_iter()
            .map(|_| Vec::with_capacity(frame_observables.len()))
            .collect();

    for frame in frame_observables {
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
