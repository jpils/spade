use std::ops::Add;

use crate::{cell::{AsUnitCell, UnitCellOps, reference::RefCell, simulation::{FittedSimCell, SimCell}}, observables::polarization, types::{AsVector, Matrix, Vector}};
use crate::prelude::{Result, Error};
use super::Observable;
use serde::Deserialize;

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Bec {
    pub longitudinal: f64,
    pub transverse: f64,
}

impl Bec {
    pub fn along_x(&self) -> Matrix {
        Matrix::from_diagonal(&Vector::new(
            self.longitudinal,
            self.transverse,
            self.transverse
        ))
    }

    pub fn along_y(&self) -> Matrix {
        Matrix::from_diagonal(&Vector::new(
            self.transverse,
            self.longitudinal,
            self.transverse
        ))
    }

    pub fn along_z(&self) -> Matrix {
        Matrix::from_diagonal(&Vector::new(
            self.transverse,
            self.transverse,
            self.longitudinal
        ))
    }

    pub fn isotropic(&self) -> Result<Matrix> {
        if self.transverse != self.longitudinal {
            return Err(Error::Generic("Longitudinal and Transverse components differ".into()));
        }

        let m = Matrix::from_diagonal(&Vector::new(
            self.transverse,
            self.transverse,
            self.transverse
        ));

        Ok(m)
    }
}

pub struct SiteBec {
    pub a: Bec,
    pub b: Bec,
    pub x: Bec
}

pub struct PolarizationSpec<'a> {
    pub bec: &'a SiteBec,
    pub lattice_const: f64
}

pub struct PolarizationCtx<'a, 'b> {
    pub fitted_ucs: &'a Vec<FittedSimCell>,
    pub ref_ucs: &'b Vec<RefCell>
}

#[derive(Clone, Debug)]
pub struct Polarization(Vector);

impl Add for Polarization {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        let res = self.0 + rhs.0;

        Polarization(res)
    }
}

impl Observable for Polarization {}

impl From<Vector> for Polarization {
    fn from(value: Vector) -> Self {
        Polarization(value)
    }
}

impl AsVector for Polarization {
    fn as_vector(&self) -> &Vector {
        &self.0
    }
    
    fn as_vector_mut(&mut self) -> &mut Vector {
        &mut self.0
    }
}

pub fn calculate_pol<'a>(
    spec: &PolarizationSpec, 
    ctx: &PolarizationCtx<'a, '_>
) -> Result<Vec<(&'a FittedSimCell, Polarization)>> {

    if ctx.fitted_ucs.len() != ctx.ref_ucs.len() {
        return Err(Error::SizeMismatch {
            expected: ctx.fitted_ucs.len(),
            got: ctx.ref_ucs.len(),
        });
    }

    let mut res: Vec<(&FittedSimCell, Polarization)> = Vec::with_capacity(ctx.fitted_ucs.len());
    for (cell, ref_uc) in ctx.fitted_ucs.iter().zip(ctx.ref_ucs) {
        let polarization_per_cell = calculate_pol_for_cell(cell, ref_uc, spec.bec, spec.lattice_const)?;
        res.push(polarization_per_cell);
    }

    Ok(res)
}

fn local_displacements_from_ref(
    fitted_uc: &FittedSimCell,
    ref_uc: &RefCell,
) -> Result<crate::types::AtomDisplacements> {
    let q = fitted_uc.alignment.unit_quaternion;
    fitted_uc
        .centered_cell()
        .rotated_cell(&q.conjugate())
        .displacements_from(ref_uc)
}

fn calculate_pol_for_cell<'a>(
    fitted_uc: &'a FittedSimCell, 
    ref_uc: &RefCell,
    bec: &SiteBec,
    lattice_const: f64
) -> Result<(&'a FittedSimCell, Polarization)> {

    const ELEMENTRY_CHARGE: f64 = 1.602_176_634e-19;
    let unit_quaternion = fitted_uc.alignment.unit_quaternion;
    let displacements = local_displacements_from_ref(fitted_uc, ref_uc)?;

    let bec_a = bec.a.isotropic()?;
    let bec_b = bec.b.isotropic()?;
    let bec_x = &[
        bec.x.along_y(), 
        bec.x.along_z(), 
        bec.x.along_x(),
        bec.x.along_y(), 
        bec.x.along_z(), 
        bec.x.along_x(),
    ];

    let pol_a = displacements.a
        .iter()
        .fold(Vector::zeros(), |acc, displacement| acc + bec_a*displacement.as_vector()) / 8.0;

    let pol_b = bec_b*displacements.b[0].as_vector();

    let pol_x = displacements.x
        .iter()
        .zip(bec_x.iter())
        .fold(Vector::zeros(), |acc, (displacement, tensor)| {
            acc + tensor * displacement.as_vector()
        }) / 2.0;
    
    let mut polarization = pol_a + pol_b + pol_x;
    polarization *= ELEMENTRY_CHARGE/lattice_const.powi(3) * 1e20; // TODO converting into correct units?

    let polarization = Polarization(unit_quaternion*polarization);

    Ok((fitted_uc, polarization))
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cell::{reference::RefCellBuilder, CellGeometry},
        types::{Cartesian, CellAlignment, Element, PermutationVariant, UQuaternion},
    };

    const EPS: f64 = 1e-12;
    const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;
    const CONVERSION: f64 = ELEMENTARY_CHARGE * 1e20;

    fn assert_vector_approx_eq(actual: &Vector, expected: &Vector) {
        let tolerance = EPS * expected.norm().max(1.0);

        assert!(
            (actual - expected).norm() <= tolerance,
            "Expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn polarization_from_vector() {
        let expected = Vector::new(1.0, -2.0, 3.0);
        let polarization = Polarization::from(expected);

        assert_vector_approx_eq(polarization.as_vector(), &expected);
    }

    #[test]
    fn polarization_add() {
        let lhs = Polarization::from(Vector::new(1.0, 2.0, 3.0));
        let rhs = Polarization::from(Vector::new(4.0, -1.0, 2.0));

        let result = lhs + rhs;
        let expected = Vector::new(5.0, 1.0, 5.0);

        assert_vector_approx_eq(result.as_vector(), &expected);
    }

    #[test]
    fn polarization_as_vector_mut() {
        let mut polarization = Polarization::from(Vector::zeros());

        *polarization.as_vector_mut() = Vector::new(1.0, 2.0, 3.0);

        let expected = Vector::new(1.0, 2.0, 3.0);

        assert_vector_approx_eq(polarization.as_vector(), &expected);
    }

    #[test]
    fn calculate_pol_for_matching_cells_returns_zero() {
        let ref_uc = reference_cell();
        let fitted_uc = fitted_from_ref(&ref_uc);
        let bec = isotropic_bec(1.0, 2.0, -2.0);

        let (_, polarization) =
            calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0)
                .unwrap();

        assert_vector_approx_eq(
            polarization.as_vector(),
            &Vector::zeros(),
        );
    }

    #[test]
    fn local_displacements_for_rigid_rotation_are_zero() {
        let ref_uc = reference_cell();
        let q = UQuaternion::from_axis_angle(&Vector::y_axis(), std::f64::consts::FRAC_PI_2);
        let fitted_uc = FittedSimCell {
            unit_cell: ref_uc.rotated_cell(&q).as_unit_cell().clone(),
            alignment: CellAlignment {
                unit_quaternion: q,
                ref_variant: PermutationVariant::R0,
            },
        };

        let displacements = local_displacements_from_ref(&fitted_uc, &ref_uc).unwrap();
        for d in displacements.a.iter().chain(displacements.x.iter()) {
            assert_vector_approx_eq(d.as_vector(), &Vector::zeros());
        }
        assert_vector_approx_eq(displacements.b[0].as_vector(), &Vector::zeros());
    }

    #[test]
    fn rotated_cell_uses_local_oxygen_bec_and_returns_global_polarization() {
        let ref_uc = reference_cell();
        let q = UQuaternion::from_axis_angle(&Vector::y_axis(), 0.4);
        let local_displacement = Vector::new(0.01, 0.02, 0.03);
        let mut rotated = ref_uc.rotated_cell(&q).as_unit_cell().clone();
        // Site 1 is -z; its BEC is longitudinal along local z.
        rotated.cell_atoms.x[1].position += Cartesian::new(q * local_displacement);
        let fitted_uc = FittedSimCell {
            unit_cell: rotated,
            alignment: CellAlignment {
                unit_quaternion: q,
                ref_variant: PermutationVariant::R0,
            },
        };
        let bec = SiteBec {
            a: isotropic(0.0),
            b: isotropic(0.0),
            x: Bec {
                longitudinal: -5.66,
                transverse: -2.0,
            },
        };

        let (_, pol) = calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0).unwrap();
        let expected = q * (bec.x.along_z() * local_displacement) * 0.5 * CONVERSION;
        assert_vector_approx_eq(pol.as_vector(), &expected);
    }

    #[test]
    fn calculate_pol_for_b_site_displacement() {
        let ref_uc = reference_cell();
        let mut fitted_uc = fitted_from_ref(&ref_uc);

        let displacement = Vector::new(0.01, 0.0, 0.0);
        fitted_uc.unit_cell.cell_atoms.b[0].position += Cartesian::new(displacement);

        let bec = isotropic_bec(0.0, 2.0, 0.0);

        let (_, polarization) =
            calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0)
                .unwrap();

        let expected = displacement * 2.0 * CONVERSION;

        assert_vector_approx_eq(polarization.as_vector(), &expected);
    }

    #[test]
    fn calculate_pol_for_x_site_displacement() {
        let ref_uc = reference_cell();
        let mut fitted_uc = fitted_from_ref(&ref_uc);

        let displacement = Vector::new(0.0, 0.02, 0.0);
        fitted_uc.unit_cell.cell_atoms.x[0].position += Cartesian::new(displacement);

        let bec = isotropic_bec(0.0, 0.0, -2.0);

        let (_, polarization) =
            calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0)
                .unwrap();

        let expected = displacement * -2.0 * 0.5 * CONVERSION;

        assert_vector_approx_eq(polarization.as_vector(), &expected);
    }

    #[test]
    fn bec_directional_tensors() {
        let bec = Bec {
            longitudinal: -5.66,
            transverse: -2.0,
        };

        let x = Matrix::from_diagonal(&Vector::new(-5.66, -2.0, -2.0));
        let y = Matrix::from_diagonal(&Vector::new(-2.0, -5.66, -2.0));
        let z = Matrix::from_diagonal(&Vector::new(-2.0, -2.0, -5.66));

        assert_eq!(bec.along_x(), x);
        assert_eq!(bec.along_y(), y);
        assert_eq!(bec.along_z(), z);
    }

    #[test]
    fn bec_isotropic_accepts_equal_components() {
        let bec = isotropic(2.54);
        assert_eq!(bec.isotropic().unwrap(), Matrix::identity() * 2.54);
    }

    #[test]
    fn bec_isotropic_rejects_unequal_components() {
        let bec = Bec {
            longitudinal: -5.66,
            transverse: -2.0,
        };
        assert!(bec.isotropic().is_err());
    }

    #[test]
    fn calculate_pol_uses_longitudinal_and_transversal_oxygen_bec() {
        let ref_uc = reference_cell();
        let displacement = Vector::new(0.01, 0.02, 0.03);
        let bec = SiteBec {
            a: isotropic(0.0),
            b: isotropic(0.0),
            x: Bec {
                longitudinal: -5.66,
                transverse: -2.0,
            },
        };

        // Cubic X-site ordering: -y, -z, -x, +y, +z, +x.
        // Both sites on an axis use the same tensor.
        for (site_index, longitudinal_axis) in [1, 2, 0, 1, 2, 0].into_iter().enumerate() {
            let mut fitted_uc = fitted_from_ref(&ref_uc);
            fitted_uc.unit_cell.cell_atoms.x[site_index].position +=
                Cartesian::new(displacement);

            let (_, polarization) =
                calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0).unwrap();

            let mut expected = displacement * -2.0 * 0.5;
            expected[longitudinal_axis] = displacement[longitudinal_axis] * -5.66 * 0.5;
            expected *= CONVERSION;

            assert_vector_approx_eq(polarization.as_vector(), &expected);
        }
    }

    #[test]
    fn calculate_pol_rejects_anisotropic_a_or_b_bec() {
        let ref_uc = reference_cell();
        let fitted_uc = fitted_from_ref(&ref_uc);

        let mut bec = isotropic_bec(2.54, 7.12, -2.0);
        bec.a.longitudinal = 3.0;
        assert!(calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0).is_err());

        let mut bec = isotropic_bec(2.54, 7.12, -2.0);
        bec.b.transverse = 3.0;
        assert!(calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0).is_err());
    }

    #[test]
    fn calculate_pol_zero_bec_returns_zero() {
        let ref_uc = reference_cell();
        let mut fitted_uc = fitted_from_ref(&ref_uc);

        fitted_uc.unit_cell.cell_atoms.b[0].position +=
            Cartesian::new(Vector::new(0.01, -0.02, 0.03));

        let bec = isotropic_bec(0.0, 0.0, 0.0);

        let (_, polarization) =
            calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0)
                .unwrap();

        assert_vector_approx_eq(
            polarization.as_vector(),
            &Vector::zeros(),
        );
    }

    #[test]
    fn calculate_pol_scales_linearly_with_bec() {
        let ref_uc = reference_cell();
        let mut fitted_uc = fitted_from_ref(&ref_uc);

        fitted_uc.unit_cell.cell_atoms.b[0].position +=
            Cartesian::new(Vector::new(0.01, 0.02, -0.01));

        let bec1 = isotropic_bec(1.0, 2.0, -2.0);
        let bec2 = isotropic_bec(3.0, 6.0, -6.0);

        let (_, pol1) =
            calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec1, 1.0)
                .unwrap();

        let (_, pol2) =
            calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec2, 1.0)
                .unwrap();

        let expected = pol1.as_vector() * 3.0;

        assert_vector_approx_eq(pol2.as_vector(), &expected);
    }

    #[test]
    fn calculate_pol_scales_with_inverse_volume() {
        let ref_uc = reference_cell();
        let mut fitted_uc = fitted_from_ref(&ref_uc);

        fitted_uc.unit_cell.cell_atoms.b[0].position +=
            Cartesian::new(Vector::new(0.01, 0.02, -0.01));

        let bec = isotropic_bec(1.0, 2.0, -2.0);

        let (_, pol1) =
            calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0)
                .unwrap();

        let (_, pol2) =
            calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 2.0)
                .unwrap();

        let expected = pol1.as_vector() / 8.0;

        assert_vector_approx_eq(pol2.as_vector(), &expected);
    }

    #[test]
    fn calculate_pol_preserves_fitted_cell_reference() {
        let ref_uc = reference_cell();
        let fitted_uc = fitted_from_ref(&ref_uc);
        let bec = isotropic_bec(1.0, 2.0, -2.0);

        let (returned_cell, _) =
            calculate_pol_for_cell(&fitted_uc, &ref_uc, &bec, 1.0)
                .unwrap();

        assert!(std::ptr::eq(returned_cell, &fitted_uc));
    }

    #[test]
    fn calculate_pol_returns_one_result_per_cell() {
        let ref_uc = reference_cell();

        let fitted_ucs = vec![
            fitted_from_ref(&ref_uc),
            fitted_from_ref(&ref_uc),
            fitted_from_ref(&ref_uc),
        ];

        let bec = isotropic_bec(1.0, 2.0, -2.0);
        let ref_ucs = vec![reference_cell(), reference_cell(), reference_cell()];

        let spec = PolarizationSpec {
            bec: &bec,
            lattice_const: 1.0,
        };

        let ctx = PolarizationCtx {
            fitted_ucs: &fitted_ucs,
            ref_ucs: &ref_ucs,
        };

        let results = calculate_pol(&spec, &ctx).unwrap();

        assert_eq!(results.len(), fitted_ucs.len());

        for (i, (cell, polarization)) in results.iter().enumerate() {
            assert!(std::ptr::eq(*cell, &fitted_ucs[i]));

            assert_vector_approx_eq(
                polarization.as_vector(),
                &Vector::zeros(),
            );
        }
    }

    #[test]
    fn calculate_pol_preserves_cell_order() {
        let ref_uc = reference_cell();

        let cell0 = fitted_from_ref(&ref_uc);

        let mut cell1 = fitted_from_ref(&ref_uc);
        cell1.unit_cell.cell_atoms.b[0].position +=
            Cartesian::new(Vector::new(0.01, 0.0, 0.0));

        let mut cell2 = fitted_from_ref(&ref_uc);
        cell2.unit_cell.cell_atoms.b[0].position +=
            Cartesian::new(Vector::new(0.0, 0.02, 0.0));

        let fitted_ucs = vec![cell0, cell1, cell2];
        let bec = isotropic_bec(0.0, 2.0, 0.0);
        let ref_ucs = vec![reference_cell(), reference_cell(), reference_cell()];

        let spec = PolarizationSpec {
            bec: &bec,
            lattice_const: 1.0,
        };

        let ctx = PolarizationCtx {
            fitted_ucs: &fitted_ucs,
            ref_ucs: &ref_ucs,
        };

        let results = calculate_pol(&spec, &ctx).unwrap();

        assert_eq!(results.len(), 3);

        for (i, (cell, polarization)) in results.iter().enumerate() {
            assert!(std::ptr::eq(*cell, &fitted_ucs[i]));

            let (_, expected) =
                calculate_pol_for_cell(
                    &fitted_ucs[i],
                    &ref_ucs[i],
                    &bec,
                    1.0,
                )
                .unwrap();

            assert_vector_approx_eq(
                polarization.as_vector(),
                expected.as_vector(),
            );
        }

        assert_vector_approx_eq(
            results[0].1.as_vector(),
            &Vector::zeros(),
        );

        assert_vector_approx_eq(
            results[1].1.as_vector(),
            &(Vector::new(0.02, 0.0, 0.0) * CONVERSION),
        );

        assert_vector_approx_eq(
            results[2].1.as_vector(),
            &(Vector::new(0.0, 0.04, 0.0) * CONVERSION),
        );
    }

    #[test]
    fn calculate_pol_empty_cells() {
        let fitted_ucs: Vec<FittedSimCell> = Vec::new();
        let ref_ucs: Vec<RefCell> = Vec::new();
        let bec = isotropic_bec(1.0, 2.0, -2.0);

        let spec = PolarizationSpec {
            bec: &bec,
            lattice_const: 1.0,
        };

        let ctx = PolarizationCtx {
            fitted_ucs: &fitted_ucs,
            ref_ucs: &ref_ucs,
        };

        let results = calculate_pol(&spec, &ctx).unwrap();

        assert!(results.is_empty());
    }

    fn reference_cell() -> RefCell {
        RefCellBuilder::new()
            .geometry(CellGeometry::Cubic)
            .lattice_constant(1.0)
            .elements(vec![
                Element::Sr,
                Element::Ti,
                Element::O,
            ])
            .permutation_variant(PermutationVariant::R0)
            .build()
            .unwrap()
    }

    fn fitted_from_ref(ref_uc: &RefCell) -> FittedSimCell {
        FittedSimCell {
            unit_cell: ref_uc.as_unit_cell().clone(),
            alignment: CellAlignment {
                unit_quaternion: UQuaternion::identity(),
                ref_variant: PermutationVariant::R0,
            },
        }
    }

    fn isotropic(value: f64) -> Bec {
        Bec {
            longitudinal: value,
            transverse: value,
        }
    }

    fn isotropic_bec(a: f64, b: f64, x: f64) -> SiteBec {
        SiteBec {
            a: isotropic(a),
            b: isotropic(b),
            x: isotropic(x),
        }
    }
}
