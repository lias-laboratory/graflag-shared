"""Write bond_books_noconst.pt: bond_books without its one constant feature.

    python3 build.py      # from this directory; needs torch and torch_geometric

Column 15 of bond_books' 21 node features is 193,978 for every node; the
others average below 1. A constant column carries no information about any
node, so a detector's scores should not depend on it; but it fixes the
direction of every feature vector (the cosine between two nodes' features
exceeds 0.9999999999 for 95% of random pairs), which made TAM's affinities all
equal to float32 precision. This variant drops that column and nothing else:
the edges, the labels and the other twenty columns are bond_books' own, in
the same order. Running a detector on both measures what the column does to
it.

The build refuses, rather than drops something else, unless column 15 is the
only constant column and is 193,978 everywhere.
"""
import torch

SOURCE = "../bond_books/bond_books.pt"
TARGET = "bond_books_noconst.pt"
COLUMN, VALUE = 15, 193978.0


def main():
    data = torch.load(SOURCE, weights_only=False)
    x = data.x
    constant = [j for j in range(x.shape[1]) if bool((x[:, j] == x[0, j]).all())]
    if constant != [COLUMN] or float(x[0, COLUMN]) != VALUE:
        raise SystemExit(f"[ERROR] expected column {COLUMN} = {VALUE:,.0f} to be the only constant "
                         f"column of {SOURCE}; constant columns: "
                         f"{[(j, float(x[0, j])) for j in constant]}")
    keep = [j for j in range(x.shape[1]) if j != COLUMN]
    out = data.clone()
    out.x = x[:, keep].clone()
    for key in data.keys():
        if key != "x" and not torch.equal(out[key], data[key]):
            raise SystemExit(f"[ERROR] {key} changed while dropping a feature column")
    torch.save(out, TARGET)
    print(f"[OK] {TARGET}: {out.num_nodes} nodes, {out.edge_index.shape[1]} edges, "
          f"{out.x.shape[1]} features (column {COLUMN} dropped), {int(out.y.sum())} anomalies")


if __name__ == "__main__":
    main()
