from empirical_distribution_analyzer.distribution_generator import DistributionGenerator

def run() -> None:
    gen = DistributionGenerator()
    unif = gen.uniform()
    print(unif)
