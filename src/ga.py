"""Genetic Algorithm for feature selection (wrapper method).

Chromosome : binary vector, one gene per candidate feature (1 = keep).
Fitness    : F1 (illicit class) of a fast LightGBM trained on the inner
             training steps (1-28) and scored on the inner validation steps
             (29-34), minus a parsimony penalty  lambda * (#kept / #total).
             The test steps (35-49) are never used.
Operators  : tournament selection, uniform crossover, bit-flip mutation (rate
             1/n), elitism.
"""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score

import config as C


class GeneticSelector:
    def __init__(self, pop=C.GA_POP, generations=C.GA_GENERATIONS, lam=C.GA_LAMBDA,
                 crossover=C.GA_CROSSOVER, elite=C.GA_ELITE, tournament=C.GA_TOURNAMENT,
                 init_keep=C.GA_INIT_KEEP, seed=C.SEED, verbose=True):
        self.pop, self.gens, self.lam = pop, generations, lam
        self.pc, self.elite, self.k = crossover, elite, tournament
        self.init_keep = init_keep
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.verbose = verbose
        self.cache = {}
        self.history = []

    def _f1(self, mask):
        key = mask.tobytes()
        if key not in self.cache:
            if mask.sum() == 0:
                self.cache[key] = 0.0
            else:
                m = LGBMClassifier(**C.LGBM_FAST_PARAMS, random_state=self.seed,
                                   n_jobs=C.N_JOBS)
                m.fit(self.Xtr[:, mask], self.ytr)
                pred = (m.predict_proba(self.Xva[:, mask])[:, 1] >= C.THRESHOLD)
                self.cache[key] = f1_score(self.yva, pred)
        return self.cache[key]

    def fitness(self, mask):
        return self._f1(mask) - self.lam * mask.mean()

    def _tournament(self, popu, fit):
        idx = self.rng.choice(len(popu), self.k, replace=False)
        return popu[idx[np.argmax(fit[idx])]]

    def fit(self, Xtr, ytr, Xva, yva, seed_masks=()):
        self.Xtr, self.ytr, self.Xva, self.yva = Xtr, ytr, Xva, yva
        n = Xtr.shape[1]
        popu = self.rng.random((self.pop, n)) < self.init_keep
        for i, m in enumerate(seed_masks):        # optional: seed known solutions
            popu[i] = m
        pm = 1.0 / n
        for g in range(self.gens + 1):
            fit = np.array([self.fitness(m) for m in popu])
            order = np.argsort(-fit)
            best = popu[order[0]]
            self.history.append(dict(generation=g, best_fitness=fit[order[0]],
                                     mean_fitness=fit.mean(), best_f1=self._f1(best),
                                     n_features=int(best.sum())))
            if self.verbose:
                h = self.history[-1]
                print(f"  GA gen {g:2d}  best F1 {h['best_f1']:.4f}  "
                      f"fitness {h['best_fitness']:.4f}  mean {h['mean_fitness']:.4f}  "
                      f"#feat {h['n_features']}")
            if g == self.gens:
                break
            new = [popu[i].copy() for i in order[:self.elite]]
            while len(new) < self.pop:
                a, b = self._tournament(popu, fit), self._tournament(popu, fit)
                if self.rng.random() < self.pc:
                    swap = self.rng.random(n) < 0.5
                    child = np.where(swap, a, b)
                else:
                    child = a.copy()
                child ^= self.rng.random(n) < pm
                new.append(child)
            popu = np.array(new)
        self.best_mask_ = best
        return self
