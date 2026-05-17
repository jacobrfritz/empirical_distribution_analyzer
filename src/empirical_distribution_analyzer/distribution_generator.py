from typing import Any, Dict, Optional, Union
import numpy as np
from numpy.typing import NDArray


class DistributionGenerator:
    """A boilerplate wrapper around NumPy's modern Generator API to cleanly

    generate various continuous, discrete, and multivariate distributions.
    """

    def __init__(self, seed: Optional[int] = None):
        """Initializes the random number generator.

        Args:
            seed: An optional integer to ensure reproducibility.
        """
        self.rng = np.random.default_rng(seed=seed)

    # =========================================================================
    # Continuous Distributions
    # =========================================================================

    def uniform(
        self, low: float = 0.0, high: float = 1.0, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Samples are uniformly distributed over the half-open interval [low, high)."""
        return self.rng.uniform(low=low, high=high, size=size)

    def normal(
        self, loc: float = 0.0, scale: float = 1.0, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Draw random samples from a normal (Gaussian) distribution.

        loc = mean, scale = standard deviation.
        """
        return self.rng.normal(loc=loc, scale=scale, size=size)

    def standard_normal(self, size: Optional[int] = None) -> NDArray[np.float64]:
        """Draw samples from a standard Normal distribution (mean=0, stdev=1)."""
        return self.rng.standard_normal(size=size)

    def exponential(
        self, scale: float = 1.0, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Draw samples from an exponential distribution.

        scale = inverse of rate (1/lambda).
        """
        return self.rng.exponential(scale=scale, size=size)

    def lognormal(
        self, mean: float = 0.0, sigma: float = 1.0, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Draw samples from a log-normal distribution with specified mean and standard deviation of the log."""
        return self.rng.lognormal(mean=mean, sigma=sigma, size=size)

    def beta(
        self, a: float, b: float, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Draw samples from a Beta distribution."""
        return self.rng.beta(a=a, b=b, size=size)

    def gamma(
        self, shape: float, scale: float = 1.0, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Draw samples from a Gamma distribution."""
        return self.rng.gamma(shape=shape, scale=scale, size=size)

    def chisquare(
        self, df: float, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Draw samples from a chi-square distribution with df degrees of freedom."""
        return self.rng.chisquare(df=df, size=size)

    def standard_t(
        self, df: float, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Draw samples from Student's t-distribution with df degrees of freedom."""
        return self.rng.standard_t(df=df, size=size)

    def f(
        self, dfnum: float, dfden: float, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Draw samples from an F distribution (dfnum = degrees of freedom in numerator, dfden = denominator)."""
        return self.rng.f(dfnum=dfnum, dfden=dfden, size=size)

    def weibull(
        self, a: float, size: Optional[int] = None
    ) -> NDArray[np.float64]:
        """Draw samples from a 1-parameter Weibull distribution (a = shape parameter)."""
        return self.rng.weibull(a=a, size=size)

    # =========================================================================
    # Discrete Distributions
    # =========================================================================

    def binomial(
        self, n: int, p: float, size: Optional[int] = None
    ) -> NDArray[np.int64]:
        """Draw samples from a binomial distribution ($n$ trials, $p$ probability of success)."""
        return self.rng.binomial(n=n, p=p, size=size)

    def bernoulli(
        self, p: float, size: Optional[int] = None
    ) -> NDArray[np.int64]:
        """Draw samples from a Bernoulli distribution (Special case of binomial where n=1)."""
        return self.rng.binomial(n=1, p=p, size=size)

    def poisson(
        self, lam: float = 1.0, size: Optional[int] = None
    ) -> NDArray[np.int64]:
        """Draw samples from a Poisson distribution (lam = expectation of interval)."""
        return self.rng.poisson(lam=lam, size=size)

    def geometric(
        self, p: float, size: Optional[int] = None
    ) -> NDArray[np.int64]:
        """Draw samples from the geometric distribution (p = probability of success on a single trial)."""
        return self.rng.geometric(p=p, size=size)

    def hypergeometric(
        self, ngood: int, nbad: int, nsample: int, size: Optional[int] = None
    ) -> NDArray[np.int64]:
        """Draw samples from a Hypergeometric distribution.

        ngood = ways to win, nbad = ways to lose, nsample = number of items
        sampled.
        """
        return self.rng.hypergeometric(ngood=ngood, nbad=nbad, nsample=nsample, size=size)

    def negative_binomial(
        self, n: float, p: float, size: Optional[int] = None
    ) -> NDArray[np.int64]:
        """Draw samples from a negative binomial distribution."""
        return self.rng.negative_binomial(n=n, p=p, size=size)

    # =========================================================================
    # Multivariate Distributions
    # =========================================================================

    def multivariate_normal(
        self,
        mean: NDArray[Any],
        cov: NDArray[Any],
        size: Optional[Union[int, tuple]] = None,
    ) -> NDArray[np.float64]:
        """Draw random samples from a multivariate normal distribution."""
        return self.rng.multivariate_normal(mean=mean, cov=cov, size=size)

    def multinomial(
        self, n: int, pvals: NDArray[Any], size: Optional[Union[int, tuple]] = None
    ) -> NDArray[np.int64]:
        """Draw samples from a multinomial distribution."""
        return self.rng.multinomial(n=n, pvals=pvals, size=size)

    def dirichlet(
        self, alpha: NDArray[Any], size: Optional[Union[int, tuple]] = None
    ) -> NDArray[np.float64]:
        """Draw samples from the Dirichlet distribution."""
        return self.rng.dirichlet(alpha=alpha, size=size)


# =============================================================================
# Example Usage
# =============================================================================
if __name__ == "__main__":
    # Instantiate with a fixed seed for reproducibility
    dg = DistributionGenerator(seed=123)

    print("--- Testing Continuous ---")
    norm_data = dg.normal(loc=10.0, scale=2.0, size=5)
    print(f"Normal Data: {norm_data}")

    print("\n--- Testing Discrete ---")
    poisson_data = dg.poisson(lam=3.5, size=5)
    print(f"Poisson Data: {poisson_data}")

    bernoulli_data = dg.bernoulli(p=0.7, size=5)
    print(f"Bernoulli Data: {bernoulli_data}")

    print("\n--- Testing Multivariate ---")
    # 2D Multivariate Normal setup
    mu = np.array([0.0, 5.0])
    covariance = np.array([[1.0, 0.5], [0.5, 2.0]])
    mv_data = dg.multivariate_normal(mean=mu, cov=covariance, size=3)
    print(f"Multivariate Normal Data:\n{mv_data}")