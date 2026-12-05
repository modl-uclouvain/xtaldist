"""Recover the integer species histogram from the composition block of R_ext."""
import numpy as np
from scipy.optimize import nnls


class CompositionRecovery:
    def __init__(self, comp_element_dict, element_list):
        # elements without an embedding (e.g. Po, At, Rn) cannot appear in the descriptor
        self.cols = np.array([i for i, e in enumerate(element_list) if e in comp_element_dict])
        self.n_elements = len(element_list)
        self.matrix = np.stack([np.asarray(comp_element_dict[element_list[i]], float) for i in self.cols], axis=1)

    def fractions(self, comp_block):
        h = np.zeros(self.n_elements)
        h[self.cols], _ = nnls(self.matrix, np.asarray(comp_block, float))
        return h / h.sum() if h.sum() > 0 else h

    def counts(self, comp_block, n_atoms):
        """Largest-remainder rounding of n_atoms * fractions to integers summing to n_atoms."""
        x = self.fractions(comp_block) * n_atoms
        out = np.floor(x)
        rest = int(round(n_atoms - out.sum()))
        if rest > 0:
            out[np.argsort(-(x - out))[:rest]] += 1
        return out.astype(np.float32)
