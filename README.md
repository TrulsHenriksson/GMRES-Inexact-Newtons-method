# GMRES + Inexact Newton's method
Two numerical algorithms, together capable of finding roots to very large systems of equations efficiently, i.e. finding $\mathbf{x} \in \mathbb{R}^N$ such that $\mathbf{f}(\mathbf{x}) = \mathbf{0}$, where $N$ can be very large.

![Solution to a particular 2D Laplace problem.](examples/laplace.png)

The Inexact Newton method linearizes the function $\mathbf{f}$, and solves the linearization approximately (hence "inexact") using GMRES. Since GMRES doesn't need the Jacobian, it is ideal as a sub-solver for very large systems. This is iterated, with the GMRES sub-solver tolerance set by the Eisenstat-Walker approach, until the specified tolerance is met.

These algorithms were written as part of the course NUMN28 Numerical Simulation of Flow Problems at Lund University. The image above is the solution to the 2D Laplace equation with some boundary conditions defined in `examples/laplace_problem.py`.

Uses the `debug_table` package [found here](https://github.com/TrulsHenriksson/debug-table/) to format the output, see `examples/laplace_output.txt` for an example.

## Goal
The main goal of this project was referentiability. I wanted to understand these algorithms really well myself, and so it was really important to me that I should make them well-documented and readable. I hope that anyone interested in understanding them will find them simpler to understand after studying this code.