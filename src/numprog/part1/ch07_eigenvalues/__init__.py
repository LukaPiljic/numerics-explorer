"""Chapter 7: Symmetric eigenvalue problem.

Notebook: notebooks/part1/07_eigenvalues.py

Modules:
    decompositions  Householder steps, Givens solve, truncated SVD,
                    Gershgorin condition bound
    eigen           symmetric eigenvalue problem
    jacobi          cyclic Jacobi method (symmetric)
    nonsymmetric    Hessenberg form, real Schur form, Arnoldi, pseudoinverse
    spectral        spectral clustering with the Fiedler vector

Import the modules themselves, e.g.
``from numprog.part1.ch07_eigenvalues import eigen``.
"""

__all__ = [
    "decompositions",
    "eigen",
    "jacobi",
    "nonsymmetric",
    "spectral",
]
