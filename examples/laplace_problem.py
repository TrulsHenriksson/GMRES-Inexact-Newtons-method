import numpy as np
from matplotlib import pyplot as plt
from typing import Callable

from gmres import gmres, Vector
from inexact_newton import inexact_newton
from debug_table import DebugTable


type GridVector = np.ndarray[tuple[int, int], np.dtype[np.floating]]


class LaplaceProblem:
    """Laplace problem on $[0, 1]\times[0, 1]$."""
    def __init__(self, Nx: int, Ny: int, boundary_condition: Callable[[np.ndarray, np.ndarray], np.ndarray]):
        self.Nx = Nx
        self.Ny = Ny
        self.boundary_condition = boundary_condition

        self.extended_xs, self.extended_ys = np.meshgrid(
            np.linspace(0.0, 1.0, self.Nx),
            np.linspace(0.0, 1.0, self.Ny),
        )
        self.extended_ys = self.extended_ys[::-1]
        # self.xs, self.ys = np.meshgrid(
        #     np.linspace(0.0, 1.0, self.Nx)[1:-1],
        #     np.linspace(0.0, 1.0, self.Ny)[1:-1],
        # )
        # self.ys = self.ys[::-1]
        self.xs = self.extended_xs[1:-1, 1:-1]
        self.ys = self.extended_ys[1:-1, 1:-1]
        self.hx = 1 / (self.Nx - 1)
        self.hy = 1 / (self.Ny - 1)


        # Values of the boundary condition on the boundary (ghost points)
        self.top_values = self.boundary_condition(self.xs[0], np.ones_like(self.ys[0]))
        self.bottom_values = self.boundary_condition(self.xs[-1], np.zeros_like(self.ys[-1]))
        self.left_values = self.boundary_condition(np.zeros_like(self.xs[:, 0]), self.ys[:, 0])
        self.right_values = self.boundary_condition(np.ones_like(self.xs[:, -1]), self.ys[:, -1])
        self.corner_values = self.boundary_condition(
            np.array([[0.0, 1.0],
                      [0.0, 1.0]]),
            np.array([[1.0, 1.0],
                      [0.0, 0.0]]),
        )

    def interpolate(self, value: float | Callable[[np.ndarray, np.ndarray], np.ndarray]) -> GridVector:
        if isinstance(value, (float, int)):
            return np.full((self.Nx - 2, self.Ny - 2), value)
        return value(self.xs, self.ys)

    def laplace_operator(self, v: GridVector) -> GridVector:
        second_diff = -4 * v
        second_diff[1:] += v[:-1]
        second_diff[0] += self.top_values
        second_diff[:-1] += v[1:]
        second_diff[-1] += self.bottom_values
        second_diff[:, 1:] += v[:, :-1]
        second_diff[:, 0] += self.left_values
        second_diff[:, :-1] += v[:, 1:]
        second_diff[:, -1] += self.right_values
        second_diff *= 1 / (self.hx * self.hy)
        return second_diff

    def extend(self, v: GridVector) -> GridVector:
        full_vector: GridVector = np.empty((v.shape[0] + 2, v.shape[1] + 2), dtype=v.dtype)
        full_vector[1:-1, 1:-1] = v
        full_vector[0, 1:-1] = self.top_values
        full_vector[-1, 1:-1] = self.bottom_values
        full_vector[1:-1, 0] = self.left_values
        full_vector[1:-1, -1] = self.right_values
        full_vector[:: self.Ny - 1, :: self.Nx - 1] = self.corner_values
        return full_vector

    def plot(self, v: GridVector, *, extend=True):
        fig = plt.figure()
        fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
        ax = fig.add_subplot(projection="3d")
        ax.set(xlabel="x", ylabel="y", zlabel="z")
        if extend:
            ax.plot_surface(self.extended_xs, self.extended_ys, self.extend(v))
        else:
            ax.plot_surface(self.xs, self.ys, v)
        plt.show()

    def reshape(self, x: Vector) -> GridVector:
        return x.reshape((self.Ny - 2, self.Nx - 2))

    def flat_laplace_operator(self, x: Vector) -> Vector:
        return self.laplace_operator(self.reshape(x)).ravel()



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=50, help="Number of grid points in x and y.")
    parser.add_argument("-p", "--print", action="store_true", help="Print debug output instead of writing to a file.")
    parser.add_argument("-d", "--depth", type=int, default=2, help="Depth of debug output")
    args = parser.parse_args()

    N: int = args.n
    problem = LaplaceProblem(N, N, boundary_condition=lambda x, y: (2 * x - 0.5)**2 + (2 * y - 1)**3)

    x0 = problem.interpolate(0.0)
    # problem.plot(x0)

    with open("./examples/laplace_output.txt", "w", encoding="utf8") as debug_output:
        x, newton_it, gmres_it = inexact_newton(
            problem.flat_laplace_operator,
            x0.ravel(),
            parent_table=DebugTable(print_depth=args.depth, file=debug_output if not args.print else None),
        )
        print("Newton iterations:", newton_it, file=debug_output if not args.print else None)
        print("GMRES iterations:", gmres_it, file=debug_output if not args.print else None)

    problem.plot(problem.reshape(x))
