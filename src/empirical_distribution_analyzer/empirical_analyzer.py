import numpy as np
import numpy.typing as npt

from typing import Protocol


class Kernel(Protocol):
    def transform(self, u:np.float32)->np.float32:...

class GaussionKernel(Kernel):
    # $$K(u) = \frac{1}{\sqrt{2\pi}} e^{-\frac{1}{2}u^2}$$
    def transform(self, u:np.float32)->np.float32:
        out = np.float32(
            (1 / np.sqrt(2.0 * np.pi))
            * np.exp(
                (-1.0/2.0)
                * np.square(u)
            )
        )
        return out

class Distribution():
    def ECDF(self, samples:npt.NDArray[np.float32])->npt.NDArray[np.float32]:
        n = len(samples)
        sorted_samples = np.sort(samples)
        ecdf = np.array([])
        for i, _ in enumerate(sorted_samples):
            X_iltx= i - 1
            ecdf = np.append(ecdf,X_iltx/n)
        return ecdf
    
    def KDE(self, samples:npt.NDArray[np.float32], h:np.float32, kernel:Kernel):
        n = len(samples)
        sorted_samples = np.sort(samples)
        sum_kernel_transform = 0
        for sample in sorted_samples:
            for other_sample in sorted_samples:
                u = (sample - other_sample) / h
                sum_kernel_transform += kernel.transform(u)
        out = np.float32(
            (
            1/(n * h)
            ) * sum_kernel_transform
        )
        return out
        
class Analyzer(Protocol):...

class EmpiricalAnalyzer(Analyzer):
    def __init__(self, samples:npt.NDArray[np.float32]):
        self.samples= samples
    
    def continuous_analyzer(self):
        pass
    