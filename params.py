from scipy.optimize import root_scalar
from math import log

class Params():

    def __init__(self, chi = 0.4, G = 1e-3, P = 1, L = 20, phi_guess = 0.5):

        # Physical constants
        T = 273 + 20    # Temperature
        R = 8.314       # Universal gas constant
        Omega = 18e-6   # Molar volume of water

        # dimensionless parameters
        self.L = L
        self.eps = 1 / L
        
        self.chi = chi  # Flory parameter
        self.G = G      # Stiffness
        self.P = P      # Peclet number
        self.beta = 1.5

        # dimensional G
        self.G_dim = self.G  / (Omega / R / T)

        # thickness
        self.h_dim = 1e-3

        # gravity
        self.g = 9.81

        # swelling
        # self.phi_0 = 1e-6

        # drying
        self.phi_0 = self.initial_porosity(phi_guess)
        self.phi_infty = 0.2

        # initial swelling ratio
        self.J_0 = 1 / (1 - self.phi_0)

        # densities
        self.rho_w = 1000
        self.rho_p = 1200
        self.rho_0 = self.phi_0 * self.rho_w + (1 - self.phi_0) * self.rho_p

        # weight parameter
        self.W = self.rho_0 * self.g * self.h_dim / self.eps**4 / self.G_dim

        # Parameters for time integration
        self.t_start = 0
        self.t_end = 10 / self.eps**2


    def Pi(self, phi_0):
        """
        Computes the osmotic stress
        """
        return -1/self.G * (1/2 * log(phi_0**2) + 1 - phi_0 + self.chi * (1 - phi_0)**2)

    def initial_porosity(self, guess):
        """
        Solves for the initial gel porosity
        """
        J = lambda phi: 1 / (1 - phi)
        fun = lambda x: 1 / J(x) * (J(x)**(2/3) - 1) - self.Pi(x)
        sol = root_scalar(fun, x0 = guess, x1 = guess + 1e-3, bracket=(1e-6, 1-1e-6), method='bisect')

        if not(sol.converged):
            print('Initial porosity solver did not converge')
            return 0
        
        else:
            return sol.root
        
    def __str__(self):
        """
        Converts object into a string so the print function
        can be used
        """
        d = self.__dict__
        str = ''
        for k in d:
            str += f'{k} = {d[k]}\n'

        return str
    

    def convert_dict(self, d):
        """
        Converts a loaded param set from a json file into
        a Param object
        """

        for i in d:
            self.__setattr__(i, d[i])
