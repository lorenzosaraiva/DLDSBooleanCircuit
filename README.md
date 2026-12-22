# Dag-Like Derivability Structures in Lean

A Lean formalization of Dag-Like Derivability Structures (DLDS), the graphs
produced by horizontal compression of natural deduction proofs in minimal
implicational logic.

It contains:

- Flow, the validity condition for a DLDS, with three equivalent local forms
  (a certificate with local checks, a Boolean grid, and readings) and its
  soundness with respect to natural deduction;
- a compressor built on the rules of horizontal compression, with the theorem
  that the compressed proof of a closed tree is valid;
- oracle circuits for verification and for proof search, with their
  correctness and resource bounds;
- bounds on the size of compressed proofs and of their certificates;
- the equivalence between the non-Hamiltonicity of a graph and the
  derivability of its formula, with checked instances on sixteen graphs with
  three to five vertices.

## Building

The Lean version is fixed in `lean-toolchain`. Run `lake exe cache get` and
then `lake build`.

## Where to start

`src/DLDS/Statements.lean` lists the statements cited in the thesis, in its
order, each with its axioms. `import DLDS` makes all of them available.
The same statements can be browsed at https://lorenzosaraiva.github.io/DLDSBooleanCircuit/.

## Layout

- `src/DLDS/`: definitions and proofs.
- `src/Measurements/`: the program that computes the tables.
- `inputs/`: the proof trees and recorded compressions that the program
  reads.
- `data/`: the tables of the thesis. `python3 data/tables.py NAME`
  regenerates the table `data/NAME.tsv`.
- `blueprint/`: the source of that site. Build it with `bash blueprint/build.sh`.

## References

1. E. H. Haeusler, J. F. Cavalcante Barros Jr., R. Callou de M. Brasil
   Filho, *On the horizontal compression of dag-derivations in minimal
   purely implicational logic*, arXiv:2206.02300.
2. R. Callou de Moura Brasil Filho, *Arguing NP = PSPACE: On the Coverage
   and Soundness of the Horizontal Compression Algorithm*, PhD thesis,
   PUC-Rio, 2024. The compressor adapts the Lean implementation of the rules
   from this work.
3. This development accompanies the PhD thesis of Lorenzo Saraiva, PUC-Rio,
   advisor Edward Hermann Haeusler.

## License

MIT. See `LICENSE`.
