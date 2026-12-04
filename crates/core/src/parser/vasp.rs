use crate::prelude::*;
use crate::types::{Atom, CoordinatesType, Element, Matrix, ReadResult, Vector, Vectors, Elements};
use std::f64;
use std::fs::File;
use std::io::{Lines, BufRead, BufReader};
use std::path::{Path};

pub fn read_poscar<P: AsRef<Path>>(filepath: P) -> Result<Vec<ReadResult>> {
    let filepath = filepath.as_ref();

    let file = File::open(filepath)?;
    let mut lines = BufReader::new(file).lines();
    
    let _comment_line = lines
        .next()
        .transpose()?
        .ok_or_else(|| Error::Format("File is empty".into()))?;

    let header = read_config_header(&mut lines)?;
    let positions = read_positions(
        header.atom_count,
        &mut lines,
        header.coordinate_type,
        header.scaling_factor,
    )?;
    let res = ReadResult { 
        positions, 
        element_count: header.n_atoms_per_element,
        cell_matrix: header.cell_matrix, 
        coordinate_type: header.coordinate_type 
    };

    Ok(vec![res])
}

pub fn read_xdatcar<P: AsRef<Path>>(filepath: P) -> Result<Vec<ReadResult>> {
    let filepath = filepath.as_ref();

    let file = File::open(filepath)?;
    let mut lines = BufReader::new(file).lines();

    let _comment_line = lines
        .next()
        .transpose()?
        .ok_or_else(|| Error::Format("File is empty".into()))?;

    let mut res: Vec<ReadResult> = Vec::new();
    let header = read_config_header(&mut lines)?;

    loop {
        let positions = read_positions(
            header.atom_count,
            &mut lines,
            header.coordinate_type,
            header.scaling_factor,
        )?;

        res.push(ReadResult {
            positions,
            element_count: header.n_atoms_per_element.clone(),
            cell_matrix: header.cell_matrix,
            coordinate_type: header.coordinate_type,
        });

        // Read the next configuration header, or stop at EOF.
        let Some(next_line) = lines.next().transpose()? else {
            break;
        };

        if !next_line.contains("configuration=") {
            return Err(Error::Format(format!(
                "Expected XDATCAR configuration header, got: {next_line}"
            )));
        }

        let next_coordinate_type = next_line
            .split_whitespace()
            .next()
            .ok_or_else(|| Error::Format("Empty XDATCAR header".into()))?
            .parse::<CoordinatesType>()?;

        if next_coordinate_type != header.coordinate_type {
            return Err(Error::Format(
                "XDATCAR coordinate type changed between frames".into()
            ));
        }
    }

    Ok(res)
}

#[derive(Debug, Clone)]
struct ConfigHeader {
    n_atoms_per_element: Vec<(Element, usize)>,
    atom_count: usize,
    cell_matrix: Matrix,
    coordinate_type: CoordinatesType,
    scaling_factor: f64,
}

fn read_config_header(lines: &mut Lines<BufReader<File>>) -> Result<ConfigHeader> {
    let scaling_factor = lines
        .next()
        .transpose()?
        .ok_or_else(|| Error::Format("Failed to read scaling factor".into()))?
        .trim()
        .parse::<f64>()?;

    if scaling_factor <= 0.0 {
        return Err(Error::Format(
            "Only positive scaling factors are currently supported".into()
        ));
    }

    let mut cell_vectors: Vec<Vector> = Vec::new();
    for _ in 0..3 {
        let lattice_vec: Vec<f64> = lines
            .next()
            .transpose()?
            .ok_or_else(|| Error::Format("Failed to read lattice vector".into()))?
            .split_whitespace()
            .map(|s| s.parse::<f64>().map_err(Into::into))
            .collect::<Result<Vec<_>>>()?;

        cell_vectors.push(Vector::from_iterator(lattice_vec));
    }

    let elements: Elements = lines
        .next()
        .transpose()?
        .ok_or_else(|| Error::Format("Failed to read elements".into()))?
        .split_whitespace()
        .map(|s| s.parse::<Element>().map_err(Into::into))
        .collect::<Result<Vec<_>>>()?;

    let element_count: Vec<usize> = lines
        .next()
        .transpose()?
        .ok_or_else(|| Error::Format("Failed to read atom count per element".into()))?
        .split_whitespace()
        .map(|s| s.parse::<usize>().map_err(Into::into))
        .collect::<Result<Vec<_>>>()?;

    let coordinate_type = lines
        .next()
        .transpose()?
        .ok_or_else(|| Error::Format("Failed to read coordinate_type".into()))?;

    let coordinate_type = coordinate_type
        .split_whitespace()
        .next()
        .ok_or_else(|| Error::Format("Empty coordinate type".into()))?;

    if coordinate_type.to_lowercase().starts_with('s') {
        todo!("Parsing POSCAR/XDATCAR with selective dynamics, not yet supported")
    }

    let cell_matrix = Matrix::from_columns(&[
        cell_vectors[0],
        cell_vectors[1],
        cell_vectors[2],
    ]) * scaling_factor;
    let coordinate_type: CoordinatesType = coordinate_type.parse()?;

    let n_atoms_per_element: Vec<(Element, usize)> = elements
       .into_iter()
       .zip(element_count)
       .collect();

    let atom_count = n_atoms_per_element
        .iter()
        .map(|(_, count)| count)
        .sum();
    
    Ok(ConfigHeader { 
        n_atoms_per_element, 
        atom_count,
        cell_matrix, 
        coordinate_type, 
        scaling_factor 
    })
}

fn read_positions(
    n_atoms: usize,
    lines: &mut Lines<BufReader<File>>,
    coordinate_type: CoordinatesType,
    scaling_factor: f64,
) -> Result<Vectors> {
    let mut positions = Vectors::with_capacity(n_atoms);

    for _ in 0..n_atoms {
        let coords: Vec<f64> = lines
            .next()
            .transpose()?
            .ok_or_else(|| Error::Format("Failed to read ion position".into()))?
            .split_whitespace()
            .map(|s| s.parse::<f64>().map_err(Into::into))
            .collect::<Result<Vec<_>>>()?;

        if coords.len() != 3 {
            return Err(Error::Format(
                format!("Expected 3 coordinates, got {}", coords.len())
            ));
        }

        let mut position = Vector::new(
            coords[0],
            coords[1],
            coords[2],
        );

        if coordinate_type == CoordinatesType::Cartesian {
            position *= scaling_factor;
        }

        positions.push(position);
    }

    Ok(positions)
}

#[cfg(test)]
mod tests;
