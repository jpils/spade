
use super::*;

use std::io::{BufRead, Write};
use tempfile::NamedTempFile;

const HEADER: &str = "\
Test structure
1.0
3.9 0.0 0.0
0.0 3.9 0.0
0.0 0.0 3.9
Sr Ti O
1 1 3
";

const OTHER_POSITIONS: &str = "\
0.5 0.5 0.5
0.5 0.5 0.0
0.5 0.0 0.5
0.0 0.5 0.5
";

fn fixture(content: &str) -> NamedTempFile {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(content.as_bytes()).unwrap();
    file
}

fn create_poscar() -> NamedTempFile {
    fixture(&format!(
        "{HEADER}Direct\n0.0 0.0 0.0\n{OTHER_POSITIONS}"
    ))
}

fn create_xdatcar() -> NamedTempFile {
    let mut file = fixture(HEADER);

    for (i, x) in [0.0, 0.125, 0.25].into_iter().enumerate() {
        writeln!(
            file,
            "Direct configuration=     {}",
            i + 1
        )
        .unwrap();

        writeln!(file, "{x:.9} 0.0 0.0").unwrap();
        write!(file, "{OTHER_POSITIONS}").unwrap();
    }

    file
}

fn expected_positions(x: f64) -> Vectors {
    vec![
        Vector::new(x, 0.0, 0.0),
        Vector::new(0.5, 0.5, 0.5),
        Vector::new(0.5, 0.5, 0.0),
        Vector::new(0.5, 0.0, 0.5),
        Vector::new(0.0, 0.5, 0.5),
    ]
}

fn expected_element_counts() -> Vec<(Element, usize)> {
    vec![
        (Element::Sr, 1),
        (Element::Ti, 1),
        (Element::O, 3),
    ]
}

#[test]
fn test_read_config_header() {
    let poscar = create_poscar();
    let file = File::open(poscar.path()).unwrap();
    let mut lines = BufReader::new(file).lines();

    lines.next().transpose().unwrap().unwrap();

    let header = read_config_header(&mut lines).unwrap();

    assert_eq!(
        header.n_atoms_per_element,
        expected_element_counts()
    );
    assert_eq!(header.atom_count, 5);
    assert_eq!(header.scaling_factor, 1.0);
    assert_eq!(
        header.cell_matrix,
        Matrix::identity() * 3.9
    );
    assert_eq!(
        header.coordinate_type,
        CoordinatesType::Direct
    );
}

#[test]
fn test_read_positions() {
    let poscar = create_poscar();
    let file = File::open(poscar.path()).unwrap();
    let mut lines = BufReader::new(file).lines();

    for _ in 0..8 {
        lines.next().transpose().unwrap().unwrap();
    }

    let positions = read_positions(
        5,
        &mut lines,
        CoordinatesType::Direct,
        1.0,
    )
    .unwrap();

    assert_eq!(positions, expected_positions(0.0));
}

#[test]
fn test_read_poscar() {
    let poscar = create_poscar();
    let result = read_poscar(poscar.path()).unwrap();

    let expected = vec![ReadResult {
        positions: expected_positions(0.0),
        element_count: expected_element_counts(),
        cell_matrix: Matrix::identity() * 3.9,
        coordinate_type: CoordinatesType::Direct,
    }];

    assert_eq!(result, expected);
}

#[test]
fn test_read_xdatcar() {
    let xdatcar = create_xdatcar();
    let result = read_xdatcar(xdatcar.path()).unwrap();

    let expected: Vec<ReadResult> = [0.0, 0.125, 0.25]
        .into_iter()
        .map(|x| ReadResult {
            positions: expected_positions(x),
            element_count: expected_element_counts(),
            cell_matrix: Matrix::identity() * 3.9,
            coordinate_type: CoordinatesType::Direct,
        })
        .collect();

    assert_eq!(result, expected);
}

#[test]
fn test_read_poscar_cartesian_scaled() {
    let poscar = fixture(
        "\
Scaled POSCAR
2.0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Sr
1
Cartesian
0.25 0.50 0.75
",
    );

    let result = read_poscar(poscar.path()).unwrap();
    let frame = &result[0];

    assert_eq!(
        frame.cell_matrix,
        Matrix::identity() * 2.0
    );
    assert_eq!(
        frame.positions,
        vec![Vector::new(0.5, 1.0, 1.5)]
    );
    assert_eq!(
        frame.coordinate_type,
        CoordinatesType::Cartesian
    );
}

#[test]
fn test_read_poscar_direct_scaled() {
    let poscar = fixture(
        "\
Scaled POSCAR
2.0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Sr
1
Direct
0.25 0.50 0.75
",
    );

    let result = read_poscar(poscar.path()).unwrap();
    let frame = &result[0];

    assert_eq!(
        frame.cell_matrix,
        Matrix::identity() * 2.0
    );
    assert_eq!(
        frame.positions,
        vec![Vector::new(0.25, 0.5, 0.75)]
    );
    assert_eq!(
        frame.coordinate_type,
        CoordinatesType::Direct
    );
}

#[test]
fn test_read_nonorthogonal_cell() {
    let poscar = fixture(
        "\
Nonorthogonal POSCAR
1.0
2.0 0.0 0.0
1.0 3.0 0.0
0.5 0.0 4.0
Sr
1
Direct
0.0 0.0 0.0
",
    );

    let result = read_poscar(poscar.path()).unwrap();

    let expected = Matrix::new(
        2.0, 1.0, 0.5,
        0.0, 3.0, 0.0,
        0.0, 0.0, 4.0,
    );

    assert_eq!(result[0].cell_matrix, expected);
}

#[test]
fn test_read_xdatcar_incomplete_frame() {
    let mut xdatcar = create_xdatcar();

    writeln!(
        xdatcar,
        "Direct configuration=     4"
    )
    .unwrap();

    writeln!(xdatcar, "0.0 0.0 0.0").unwrap();

    assert!(read_xdatcar(xdatcar.path()).is_err());
}

#[test]
fn test_read_xdatcar_invalid_header() {
    let mut xdatcar = create_xdatcar();

    writeln!(xdatcar, "Invalid configuration header").unwrap();

    assert!(read_xdatcar(xdatcar.path()).is_err());
}

#[test]
fn test_read_xdatcar_changed_coordinate_type() {
    let mut xdatcar = create_xdatcar();

    writeln!(
        xdatcar,
        "Cartesian configuration=     4"
    )
    .unwrap();

    assert!(read_xdatcar(xdatcar.path()).is_err());
}

#[test]
fn test_read_poscar_invalid_scaling_factor() {
    let poscar = fixture(
        "\
Invalid scale
0.0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Sr
1
Direct
0.0 0.0 0.0
",
    );

    assert!(read_poscar(poscar.path()).is_err());
}

#[test]
fn test_read_poscar_missing_positions() {
    let poscar = fixture(
        "\
Missing positions
1.0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Sr
2
Direct
0.0 0.0 0.0
",
    );

    assert!(read_poscar(poscar.path()).is_err());
}
