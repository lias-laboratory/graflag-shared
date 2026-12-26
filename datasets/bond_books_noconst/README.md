# bond_books without its constant feature

A sensitivity variant of `bond_books`, not a benchmark graph: the main tables
use `bond_books` as published.

Column 15 of `bond_books`' 21 node features is 193,978 for every node; the
other twenty average below 1. A constant column says nothing about any node,
so a detector's ranking should not depend on it. It does fix the direction of
every node's feature vector: the cosine between two nodes' features exceeds
0.9999999999 for 95% of random pairs. Running a detector on both graphs measures what the
column does to it.

## Files

- `bond_books_noconst.pt`: a PyG `Data` with `x` (1,418 x 20), `edge_index`
  (3,695 edges) and `y` (28 anomalies). Everything but column 15 of `x` is
  `bond_books`' own, in the same order.
- `build.py`: writes it from `../bond_books/bond_books.pt`. It refuses unless
  column 15 is the only constant column and equals 193,978. It needs torch
  and torch_geometric, which the manager may not have; the file on the share
  was built in a method image (torch 2.4.0, torch_geometric 2.6.1) and has
  sha256 `15611f6209ac667b2f77e977d13953c77fc765c4659396ffa1428ac6d14be6ae`.

The methods accept it through their `bond_*` pattern. `diffgad` and `ada_gad`
list their graphs by name and load them their own way, so they do not.

