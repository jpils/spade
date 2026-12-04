use anyhow::{Result, Error};
use spade_core::cell::reference::RefCellBuilder;
use spade_core::geometry::NearestNeighbors;
use spade_core::observables::BinnedObservable;
use spade_core::observables::op::{Op, OpSpec, OpCtx};
use spade_core::observables::polarization::{Polarization, PolarizationCtx, PolarizationSpec, SiteBec};
use spade_core::statistics::averaging::crosssection_average_vec;
use spade_core::types::{AsVector, Matrix, PermutationVariant, Vector};
use spade_core::{cell::simulation::FittedSimCell, observables::{self, Observable, ObservableKind}};

use crate::config::{ConfigSpec};

pub(super) enum BinnedObservableResult {
    OP(BinnedObservable<Op>), 
    Polarization(BinnedObservable<Polarization>),
}

#[derive(Debug, Clone)]
pub(super) enum ObservableResult<'a> {
    OP(Vec<(&'a FittedSimCell, Op)>),
    Polarization(Vec<(&'a FittedSimCell, Polarization)>),
    Strain { epsilon: Matrix },
    GammaMode { gamma: Vector },
    DwDiffusionConst { diff_const: f64 }
}

pub(super) fn calculate_observables<'a>(
    fitted_cells: &'a Vec<FittedSimCell>,
    b_b_nns: &Vec<NearestNeighbors>,
    spec: &ConfigSpec,
) -> Result<Vec<ObservableResult<'a>>> {

    let mut results = Vec::with_capacity(
        spec.observables.observables.len()
    );

    for obs in &spec.observables.observables {
        let result = match obs {
            ObservableKind::OP =>
                calculate_op(fitted_cells, b_b_nns, spec)?,

            ObservableKind::Polarization =>
                calculate_pol(fitted_cells, spec)?,

            ObservableKind::Strain => todo!(),
            ObservableKind::GammaMode => todo!(),
            ObservableKind::DwDiffusionConst => todo!(),
        };

        results.push(result);
    }

    Ok(results)
}

pub(super) fn cross_section_avg(
    observables: Vec<ObservableResult>,
    fitted_cells: &Vec<FittedSimCell>,
    threshold: f64
) -> Vec<BinnedObservableResult> {

    let mut binned_obs: Vec<BinnedObservableResult> = Vec::with_capacity(observables.len());
    for res in observables {
        let binned = match res {
            ObservableResult::OP(op) => {
                let binned_op = crosssection_average_vec(&op, threshold);
                BinnedObservableResult::OP(binned_op)
            }
            ObservableResult::Polarization(pol) => {
                let binned_pol = crosssection_average_vec(&pol, threshold);
                BinnedObservableResult::Polarization(binned_pol)
            }
            _ => todo!() 
        };

        binned_obs.push(binned);
    }
    binned_obs
}

fn calculate_op<'a>(
    fitted_cells: &'a Vec<FittedSimCell>, 
    b_b_nns: &Vec<NearestNeighbors>,
    spec: &ConfigSpec
) -> Result<ObservableResult<'a>> {

    let ref_cell = RefCellBuilder::new()
        .geometry(spec.cell.geometry)
        .permutation_variant(PermutationVariant::R0)
        .lattice_constant(spec.cell.lattice_constant)
        .elements(spec.cell.elements.clone().into())
        .build()?;

    let ctx = OpCtx {
        fitted_ucs: fitted_cells.iter().collect(),
        ref_uc: &ref_cell,
        b_site_nearest_neighbors: b_b_nns
    };

    let spec = OpSpec {
        lattice_const: spec.cell.lattice_constant,
        elements: spec.cell.elements.into(),
        geometry: spec.cell.geometry
    };

    let op = spade_core::observables::op::calculate_op(&spec, &ctx)?;

    Ok(ObservableResult::OP(op))
}

fn calculate_pol<'a>(
    fitted_cells: &'a Vec<FittedSimCell>,
    config: &ConfigSpec,
) -> Result<ObservableResult<'a>> {
    let pol_config = config.observables.polarization.as_ref()
        .ok_or_else(|| anyhow::anyhow!("BEC not set!"))?;

    let bec = SiteBec {
        a: pol_config.bec_a,
        b: pol_config.bec_b,
        x: pol_config.bec_x,
    };

    let mut ref_cell_builder = RefCellBuilder::new();
    ref_cell_builder
        .geometry(config.cell.geometry)
        .lattice_constant(config.cell.lattice_constant)
        .elements(config.cell.elements.into());

    let ref_cells = fitted_cells
        .iter()
        .map(|cell| {
            ref_cell_builder
                .permutation_variant(cell.alignment.ref_variant)
                .build()
        })
        .collect::<Result<Vec<_>, _>>()?;

    let pol_spec = PolarizationSpec {
        bec: &bec,
        lattice_const: config.cell.lattice_constant,
    };

    let ctx = PolarizationCtx {
        fitted_ucs: fitted_cells,
        ref_ucs: &ref_cells,
    };

    let polarization =
        spade_core::observables::polarization::calculate_pol(
            &pol_spec,
            &ctx,
        )?;

    Ok(ObservableResult::Polarization(polarization))
}
