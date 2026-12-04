# SPADE (Structural Perovskite Analysis of Domain Wall Environments)

## pipeline 
1. read configurations
2. find unit cells
3. cluster domains & domain walls
4. find domain seed
5. find orientation of unit cells in domains
6. extract observables (cross-section-averaged)
7. block avergaging for trajectories
8. write each observable into files in a result directory

## Example
To run spade on the example configurations run
'''
cd examples
''
and then 
'''
cargo run --release -p spade -- analyze --config spade-example.toml
'''

The output is saved in res/poscar_example
