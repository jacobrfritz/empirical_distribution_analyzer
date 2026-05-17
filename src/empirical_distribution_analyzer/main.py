import numpy as np

from empirical_distribution_analyzer.distribution_generator import DistributionGenerator
from empirical_distribution_analyzer.empirical_analyzer import Distribution, GaussionKernel

def run() -> None:
    gen = DistributionGenerator()
    l = np.array([])
    for _ in range(50):
        unif = gen.uniform()
        np.append(l,np.float32(unif))
    kernel = GaussionKernel()
    dist = Distribution()
    
    kde = dist.KDE(l, np.float32(0.1), kernel)
        
    print(kde)