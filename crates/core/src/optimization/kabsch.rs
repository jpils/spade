use nalgebra::Rotation3;

use crate::{cell::{ AsUnitCell, reference::RefCell, simulation::SimCell, }, prelude::{Error, Result}, types::{AsVector, Matrix, UQuaternion, Vector}};

pub fn kabsch(
    reference_uc: &RefCell,
    simulation_uc: &SimCell,
) -> Result<UQuaternion> {

    let reference = &reference_uc.as_unit_cell().cell_atoms.a;
    let simulation = &simulation_uc.as_unit_cell().cell_atoms.a;

    if reference.len() != simulation.len() {
        return Err(Error::SizeMismatch {
            expected: reference.len(),
            got: simulation.len(),
        });
    }

    if reference.len() < 3 {
        return Err(Error::Generic(
            "Kabsch requires at least three corresponding atoms".into(),
        ));
    }

    let n = reference.len() as f64;

    let ref_center = reference.iter()
        .fold(Vector::zeros(), |acc, atom| {
            acc + atom.position.as_vector()
        }) / n;

    let sim_center = simulation.iter()
        .fold(Vector::zeros(), |acc, atom| {
            acc + atom.position.as_vector()
        }) / n;

    let mut h = Matrix::zeros();

    for (ref_atom, sim_atom) in reference.iter().zip(simulation) {
        let a = ref_atom.position.as_vector() - ref_center;
        let b = sim_atom.position.as_vector() - sim_center;

        h += a * b.transpose();
    }

    let svd = h.svd(true, true);

    let u = svd.u.ok_or_else(|| {
        Error::Generic("Kabsch SVD did not return U".into())
    })?;

    let v_t = svd.v_t.ok_or_else(|| {
        Error::Generic("Kabsch SVD did not return Vᵀ".into())
    })?;

    let max_singular = svd.singular_values.max();
    let rank = svd.singular_values
        .iter()
        .filter(|&&s| s > max_singular * 1e-12)
        .count();

    if !max_singular.is_finite() || rank < 2 {
        return Err(Error::Generic(
            "Kabsch: degenerate covariance matrix".into(),
        ));
    }

    let v = v_t.transpose();
    let u_t = u.transpose();

    let mut d = Matrix::identity();

    if (v * u_t).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }

    let rotation_matrix = v * d * u_t;

    let rotation = Rotation3::from_matrix_unchecked(rotation_matrix);

    Ok(UQuaternion::from_rotation_matrix(&rotation))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{
        cell::{
            CellGeometry,
            UnitCellOps,
            reference::RefCellBuilder,
        },
        types::{Element, PermutationVariant},
    };

    fn reference_cell() -> RefCell {
        RefCellBuilder::new()
            .geometry(CellGeometry::Cubic)
            .lattice_constant(3.905)
            .elements(vec![Element::Sr, Element::Ti, Element::O])
            .permutation_variant(PermutationVariant::R0)
            .build()
            .unwrap()
    }

    #[test]
    fn kabsch_identity() {
        let reference = reference_cell();

        let simulation =
            SimCell(reference.as_unit_cell().clone());

        let q = kabsch(&reference, &simulation).unwrap();

        assert!(q.angle() < 1e-10);
    }

    #[test]
    fn kabsch_recovers_known_rotation() {
        let reference = reference_cell();

        let expected = UQuaternion::from_axis_angle(
            &Vector::y_axis(),
            0.42,
        );

        let rotated = reference.rotated_cell(&expected);

        let simulation = SimCell(
            rotated.as_unit_cell().clone()
        );

        let actual = kabsch(&reference, &simulation).unwrap();

        let difference = actual.inverse() * expected;

        assert!(
            difference.angle() < 1e-10,
            "Expected {expected:?}, got {actual:?}"
        );
    }
}
