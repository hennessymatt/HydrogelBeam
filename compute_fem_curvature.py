import numpy as np
from scipy.optimize import least_squares

def compute_fem_curvature(fname):
    """
    This function computes the *current* curvature from FE solutions
    by fitting a quadratic function to the vertical displacement.
    This method works provided the curvature is not too large.
    The commented code will fit a circle to the displacmement instead.

    Inputs:
    -------
    fname - a string with a file name of FE data

    Outputs:
    --------

    t = NumPy array of time points
    kappa = NumPy array of curvatures
    error = an error metric used to describe the quality of fit 
            (not implemented currently)
    """

    D = np.loadtxt(fname, delimiter=',', skiprows=1)
    Nt = int(D[-1, 0])

    t = np.zeros(Nt)
    kappa = np.zeros_like(t)
    error = np.zeros_like(t)

    for n in range(Nt):

        ind = D[:, 0] == n
                
        t[n] = D[ind, 1][0]

        u = D[ind, 2]
        w = D[ind, 3]
        x = D[ind, -3]

        p = np.polyfit(x + u, w, 2)
        kappa[n] = 2 * p[0]

        # sol = least_squares(lambda X: cost(X, x + u, w), [1e-1, 0], xtol = 1e-10, ftol = 1e-10)
        # kappa[n] = 1 / sol.x[0]
        # error[n] = sol.cost

    return t, kappa, error


def cost(X, x_data, y_data):
    """
    Cost function used to compute the error between a circle and 
    the displacement.

    Inputs:
    -------

    X - the fitted parameters for the circle
    x_data - the x data points for the circle (from FE data)
    y_data - the y data points for the circle (from FE data)

    Outputs:
    --------

    cost - NumPy array of the error

    """

    cost = np.sqrt(x_data**2 + (y_data - X[1])**2)- X[0]
    return cost