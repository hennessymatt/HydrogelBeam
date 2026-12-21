"""
Numerically solves the beam model assuming constant curvature
so the x dependence of the problem can be removed.  This is true
when there are no body forces or tractions acting on the beam.
The method of lines is used to solve the beam model; space is
discretised using finite differences.

The beam model is non-dimensional.  Time has been scaled 
using the poroelastic time; the vertical coordinate (z) has
been scaled using the pre-swollen height of the beam (H).  The
curvature has been scaled with H/L^2, where L is the 
dimensional length of the pre-swollen beam.
"""

import numpy as np
from scipy.integrate import solve_ivp

def Pi_prime(Phi, p):
    """
    Calculates the derivative of the osmotic stress
    """
    return (2 * Phi * p.chi - Phi + p.phi_0 - 1) * (-1 + p.phi_0) ** 2 / p.G / (1 + Phi - p.phi_0) ** 3 / Phi

def D_w(J_A, p):
    """
    Dimensionless water diffusivity
    """

    return J_A**(p.beta)

def D(Phi, p):
    """"
    Effective diffusion coefficient
    """

    J = 1 + Phi - p.phi_0
    D = Phi * D_w(J, p) / J**(2/3) * (1 / p.J_0 / J**2 - Pi_prime(Phi, p))

    return D

def M(Phi, p):
    """
    Curvature diffusion coefficient
    """

    J = 1 + Phi - p.phi_0
    M = Phi * D_w(J, p) / J**(4/3) / p.J_0**(1/3)

    return M

def V_evap(t, Phi, p):
    """
    
    """

    J = 1 + Phi - p.phi_0
    phi = Phi / J

    return (phi - p.phi_infty) / abs(p.phi_0 - p.phi_infty)

def V_swelling(t, Phi, p):
    """
    A piecewise swelling flux
    """
    if t < p.t_in:
        return 1
    else:
        return 0

def V_none(t, Phi, p):
    return 0


def Phi_ode(t, Phi, E_plus, E_minus, pars):
    """
    The ODE for the mean solvent fraction
    """

    J = 1 + Phi - pars.phi_0
    Sigma = E_plus(t, Phi, pars) + E_minus(t, Phi, pars)

    return -pars.eps**2 * pars.P * Sigma * J**(2/3)

def system(t, U, E_plus, E_minus, pars):
    """
    Implements the RHS of the diffusion eqn for \Gamma
    and the mean of \Phi
    """

    N = pars.N
    z = pars.z
    dz = 1 / N

    F = np.zeros_like(U)

    # extract variables
    Gamma = U[0:N-1]
    Phi_bar = U[N-1]

    # evaluate diffusion coeffs
    D_e = D(Phi_bar, pars)
    M_e = M(Phi_bar, pars)

    # calculate variables
    J_bar = 1 + Phi_bar - pars.phi_0
    kappa_L = -2 / J_bar**(2/3) * np.trapz((1/4 - z[1:-1]**2) * Gamma, z[1:-1])

    # \Gamma at the top (plus) and bottom (minus) boundaries
    Gamma_plus = 1 / D_e * (-pars.P * E_plus(t, Phi_bar, pars) * J_bar**(2/3) - M_e * kappa_L)
    Gamma_minus = 1 / D_e * (pars.P * E_minus(t, Phi_bar, pars) * J_bar**(2/3) - M_e * kappa_L)    
    
    # Build the RHS of the diffusion eqn
    F[1:N-2] = D_e  * (
        Gamma[2:] - 2 * Gamma[1:N-2] + Gamma[0:N-3]
    ) / dz**2

    F[0] = D_e  * (
                Gamma[1] - 2 * Gamma[0] + Gamma_minus
            ) / dz**2
        

    F[N-2] = D_e  * (
            Gamma_plus - 2 * Gamma[N-2] + Gamma[N-3]
        ) / dz**2
    
    # Build the RHS of the ode for Phi_bar
    F[N-1] = Phi_ode(t, Phi_bar, E_plus, E_minus, pars)

    return F

def solver(pars, E_plus = V_evap, E_minus = V_none, U_0 = None):
    """
    Solves the reduced order model using the method of lines.
    The model is non-dim as in the manuscript; time is rescaled
    by the poroelastic time and curvature by H/L**2

    Inputs
    ------

    pars: a Params object

    Outputs
    -------

    time: a NumPy array of time points 
    kappa: the gel curvature
    Phi_bar: the average value of Phi
    Gamma: vertical gradient of Phi
    """

    # Spatial discretisation
    N = 100
    pars.N = N
    pars.z = np.linspace(-1/2, 1/2, N+1)

    # Initial conditions
    if U_0 is None:
        Gamma = 0 * np.ones(N-1)
        Phi_bar = pars.phi_0
    else:
        Gamma = U_0[:-1]
        Phi_bar = U_0[-1]

    # Global initial condition vector
    U = np.r_[Gamma, Phi_bar]

    # Solve the ODE system
    sol = solve_ivp(
        system,
        t_span=(pars.t_start, pars.t_end),
        y0=U,
        method='LSODA',
        args=(E_plus, E_minus, pars),
        rtol = 1e-8, 
        atol = 1e-8
    )

    # post-processing
    t = sol.t
    Gamma = sol.y[:N-1,:]
    Phi_bar = sol.y[N-1,:]
    J_bar = 1 + Phi_bar - pars.phi_0
    kappa = -2 / J_bar**(2/3) * np.trapz(Gamma * np.reshape((1/4 - pars.z[1:-1]**2), (N-1,1)), pars.z[1:-1], axis=0)
    
    return t, kappa, Phi_bar, Gamma

