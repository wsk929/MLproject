"""My algorithm: a checkpoint-aware multi-fidelity funnel.

Strategy
--------
1. Cover every clone at least once on a plate (cheapest possible screening).
2. Explore recipes in MBR with a Sobol design on the leading clones.
3. Refine in MBR *before* the first Pilot run. A Pilot batch costs far more than
   an MBR batch, so buying local evidence first stops us wasting the expensive
   one on a recipe that only looked good among a handful of random points.
4. Alternate Pilot runs between promoting the best untried MBR recipe and
   refining the best Pilot recipe so far, so a single poor Pilot result cannot
   anchor the rest of the search.

Every cost, bound, batch size and checkpoint is read from `lab`, so the same
code adapts to a grading lab with different clones, budget or costs.
"""
import numpy as np
import sobol_seq
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

# Full names (as on your Imperial ID card) and CIDs of everyone in the group.
STUDENT_NAMES = ["Sharlott Kwok 02443274", "Teammate Name 07654321"]


def _rows(lab, reactor, clones, recipes):
    x = np.empty((len(clones), 2 + len(lab.bounds)), dtype=object)
    x[:, 0] = reactor
    x[:, 1] = list(clones)
    for j in range(len(lab.bounds)):
        x[:, 2 + j] = [float(r[j]) for r in recipes]
    return x


def _sobol(lab, n, skip):
    unit = sobol_seq.i4_sobol_generate(len(lab.bounds), n + skip)[skip:]
    lows = np.array([b[0] for b in lab.bounds], dtype=float)
    highs = np.array([b[1] for b in lab.bounds], dtype=float)
    return lows + unit * (highs - lows)


def _perturb(rng, lab, recipe, scale):
    out = np.array([float(v) for v in recipe])
    for j, (low, high) in enumerate(lab.bounds):
        out[j] = np.clip(out[j] + rng.normal(0.0, scale * (high - low)), low, high)
    return out


def _clone_ranking(data, lab):
    plates = {}
    for row, titer in data:
        if row[0] == lab.screening_reactor:
            key = tuple(round(float(v), 6) for v in row[2:6])
            plates.setdefault(key, []).append((row[1], titer))
    score = {}
    for wells in plates.values():
        median = max(float(np.median([t for _, t in wells])), 1e-9)
        for clone, titer in wells:
            score[clone] = max(score.get(clone, 0.0), titer / median)
    return [c for c, _ in sorted(score.items(), key=lambda kv: -kv[1])]


def _ranked(data, reactor):
    return sorted((d for d in data if d[0][0] == reactor), key=lambda d: -d[1])


def _recipe_of(row):
    return np.array([float(v) for v in row[2:]])


def _normalise(x, bounds):
    """(n, 12) raw recipes -> (n, 12) in the unit cube."""
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    return (np.asarray(x, dtype=float) - lows) / (highs - lows)


def _matern52(A, B, lengthscale, variance):
    """(n, 12) and (m, 12) normalised -> (n, m) covariance."""
    diff = A[:, None, :] - B[None, :, :]        # (n, m, 12)
    d = np.sqrt(np.sum(diff ** 2, axis=-1))     # (n, m) Euclidean distances
    r = d / lengthscale
    return variance * (1 + np.sqrt(5)*r + 5*r**2/3) * np.exp(-np.sqrt(5)*r)


def _neg_log_marginal_likelihood(log_params, X, y):
    lengthscale, variance, noise = np.exp(log_params)
    n = len(y)

    K = _matern52(X, X, lengthscale, variance)
    K[np.diag_indices_from(K)] += noise + 1e-8

    try:
        L = cho_factor(K, lower=True)
    except np.linalg.LinAlgError:
        return 1e10

    alpha = cho_solve(L, y)

    # Negative log marginal likelihood
    data_fit = 0.5 * np.dot(y, alpha)
    complexity_penalty = np.sum(np.log(np.diag(L[0])))
    constant = 0.5 * n * np.log(2 * np.pi)

    return data_fit + complexity_penalty + constant


def _fit_gp(X_raw, y_raw, bounds, rng):
    """Fit hyperparameters by maximum marginal likelihood, with restarts."""
    X = _normalise(X_raw, bounds)
    y_mean, y_std = float(np.mean(y_raw)), float(np.std(y_raw)) or 1.0
    y = (np.asarray(y_raw, dtype=float) - y_mean) / y_std

    best = None
    for _ in range(3):                      # restarts: the likelihood is multimodal
        x0 = np.log([rng.uniform(0.2, 1.5), rng.uniform(0.5, 2.0), rng.uniform(1e-3, 0.1)])
        try:
            res = minimize(_neg_log_marginal_likelihood, x0, args=(X, y), method="L-BFGS-B")
        except Exception:
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        return None

    lengthscale, variance, noise = np.exp(best.x)
    K = _matern52(X, X, lengthscale, variance)
    K[np.diag_indices_from(K)] += noise + 1e-8
    L = cho_factor(K, lower=True)
    return {
        "X": X, "L": L, "alpha": cho_solve(L, y),
        "lengthscale": lengthscale, "variance": variance,
        "y_mean": y_mean, "y_std": y_std, "best_y": float(np.max(y)),
    }


def _predict(gp, X_new_raw, bounds):
    """Return (mean, std) in original titer units."""

    Xs = _normalise(X_new_raw, bounds)

    Ks = _matern52(
        gp["X"], Xs,
        gp["lengthscale"],
        gp["variance"]
    )  # (n_train, n_new)

    # Predictive mean (standardised units)
    mu = Ks.T @ gp["alpha"]

    # Predictive variance
    v = cho_solve(gp["L"], Ks)
    var = gp["variance"] - np.sum(Ks * v, axis=0)
    var = np.maximum(var, 1e-12)

    # Convert back to original titer units
    mean = mu * gp["y_std"] + gp["y_mean"]
    std = np.sqrt(var) * gp["y_std"]

    return mean, std


def _expected_improvement(gp, X_candidates_raw, bounds, xi=0.01):
    # Predictive mean and standard deviation
    mu, sigma = _predict(gp, X_candidates_raw, bounds)

    # Convert predictions to standardised units
    mu_s = (mu - gp["y_mean"]) / gp["y_std"]
    sigma_s = sigma / gp["y_std"]
    sigma_s = np.maximum(sigma_s, 1e-9)

    # Calculate expected improvement
    improvement = mu_s - gp["best_y"] - xi
    z = improvement / sigma_s

    ei = improvement * norm.cdf(z) + sigma_s * norm.pdf(z)

    return ei

def _upper_confidence_bound(gp, X_candidates_raw, bounds, beta=2.0):
    """UCB acquisition: mu + beta*sigma.

    The maximisation counterpart of the lower confidence bound. Unlike expected
    improvement, the exploration/exploitation balance is set explicitly by beta
    rather than emerging from an expectation: beta=1 is near-greedy, beta=3
    explores hard. Scores are computed in standardised units so that beta means
    the same thing whatever the titer scale.
    """
    mu, sigma = _predict(gp, X_candidates_raw, bounds)
    mu_s = (mu - gp["y_mean"]) / gp["y_std"]
    sigma_s = sigma / gp["y_std"]
    return mu_s + beta * sigma_s


def _propose(gp, lab, rng, incumbents, n, step=0.15, n_candidates=400,
             acquisition="ei", beta=2.0):
    """Return the n recipes scoring highest on the chosen acquisition function."""

    half = n_candidates // 2

    # Generate candidates using Sobol sampling
    candidates = list(
        _sobol(lab, half, int(rng.integers(1, 5000)))
    )

    # Generate additional candidates by perturbing incumbents
    for _ in range(n_candidates - half):
        parent = incumbents[int(rng.integers(len(incumbents)))]
        candidates.append(_perturb(rng, lab, parent, step))

    candidates = np.array(candidates, dtype=float)

    # Score every candidate with the chosen acquisition function
    if acquisition == "ucb":
        score = _upper_confidence_bound(gp, candidates, lab.bounds, beta)
    else:
        score = _expected_improvement(gp, candidates, lab.bounds)

    # Select the n best
    best_indices = np.argsort(-score)[:n]

    return candidates[best_indices]


ACQUISITION = "ucb"  # "ei" or "ucb"; benchmarking favoured ucb on the practice seeds
BETA = 4.0           # exploration weight, used only when ACQUISITION == "ucb"


def my_algorithm(initial_x, initial_y, lab, seed):
    rng = np.random.default_rng(seed)
    data = [(row, float(t)) for row, t in zip(initial_x, initial_y)]

    screen, mbr, pilot = lab.screening_reactor, "MBR", lab.objective_reactor
    pilot_cost, mbr_cost = lab.batch_cost(pilot), lab.batch_cost(mbr)
    plate_size, mbr_size = lab.batch_sizes[screen], lab.batch_sizes[mbr]
    sobol_cursor = 1
    tried_at_pilot = set()

    def run(x):
        titers, _ = lab(x)
        if len(titers) == 0:
            return False
        for row, titer in zip(x, titers):
            data.append((row, float(titer)))
        return True

    def next_checkpoint():
        for checkpoint in lab.score_checkpoints:
            if lab.spent < checkpoint:
                return checkpoint
        return None

    def must_pilot_now():
        """True when the next checkpoint is close enough that Pilot can't wait."""
        checkpoint = next_checkpoint()
        if checkpoint is None:
            return False
        return checkpoint - lab.spent <= pilot_cost + mbr_cost

    def key_of(row):
        return (row[1], tuple(round(float(v), 4) for v in row[2:]))

    # ------------------------------------------------- 1. cover every clone on a plate
    seen = {row[1] for row, _ in data if row[0] == screen}
    while lab.can_run(screen):
        missing = [c for c in lab.celltypes if c not in seen]
        if not missing:
            break
        ranked = _clone_ranking(data, lab)
        wells = missing[:plate_size]
        wells += [c for c in ranked if c not in wells][: plate_size - len(wells)]
        while len(wells) < plate_size:
            wells.append(str(rng.choice(lab.celltypes)))
        temperature, ph, glucose, glutamine = [
            rng.uniform(low + 0.25 * (high - low), high - 0.25 * (high - low)) for low, high in lab.bounds[:4]
        ]
        if not run(lab.plate(wells[:plate_size], temperature, ph, glucose, glutamine)):
            break
        seen |= set(wells[:plate_size])

    # ------------------------------------------------- 2. Sobol in MBR on leading clones
    if lab.can_run(mbr) and not must_pilot_now():
        leaders = _clone_ranking(data, lab)[:mbr_size] or list(lab.celltypes[:mbr_size])
        clones = [leaders[i % len(leaders)] for i in range(mbr_size)]
        recipes = _sobol(lab, mbr_size, sobol_cursor)
        sobol_cursor += mbr_size
        run(_rows(lab, mbr, clones, recipes))

    # ------------------------------------------------- 3. refine in MBR before any Pilot
    # The key fix: $2,000 of local search here stops us wasting $3,000 at Pilot.
    if lab.can_run(mbr) and not must_pilot_now():
        parents = [row for row, _ in _ranked(data, mbr)[:2]]
        if parents:
            picks = [parents[i % len(parents)] for i in range(mbr_size)]
            recipes = [_perturb(rng, lab, _recipe_of(p), 0.15) for p in picks]
            run(_rows(lab, mbr, [p[1] for p in picks], recipes))

    # ------------------------------------------------- 4. alternate Pilot and MBR refinement
    step = 0.15
    promote_next = True  # alternate: promote best untried MBR recipe / refine best Pilot
    while lab.affordable_reactors():
        if lab.can_run(pilot) and must_pilot_now():
            pilot_rows = _ranked(data, pilot)
            mbr_rows = [row for row, _ in _ranked(data, mbr) if key_of(row) not in tried_at_pilot]

            candidate, recipe = None, None
            if (promote_next or not pilot_rows) and mbr_rows:
                candidate = mbr_rows[0]
                recipe = _recipe_of(candidate)
            elif pilot_rows:
                candidate = pilot_rows[0][0]
                recipe = _perturb(rng, lab, _recipe_of(candidate), step)
            elif mbr_rows:
                candidate = mbr_rows[0]
                recipe = _recipe_of(candidate)

            if candidate is None:
                break
            tried_at_pilot.add(key_of(candidate))
            if not run(_rows(lab, pilot, [candidate[1]], [recipe])):
                break
            promote_next = not promote_next
            step = max(0.05, step * 0.85)
            continue

        if lab.can_run(mbr):
            # Fit a GP to the MBR data and let expected improvement choose the
            # next batch. Falls back to local perturbation when the fit fails or
            # there is too little data to support one.
            mbr_rows = _ranked(data, mbr)
            gp = None
            if len(mbr_rows) >= 8:
                X = np.array([_recipe_of(r) for r, _ in mbr_rows], dtype=float)
                y = np.array([t for _, t in mbr_rows], dtype=float)
                gp = _fit_gp(X, y, lab.bounds, rng)

            if gp is not None:
                incumbents = [_recipe_of(r) for r, _ in mbr_rows[:3]]
                recipes = _propose(gp, lab, rng, incumbents, mbr_size, step,
                                   acquisition=ACQUISITION, beta=BETA)
                clones = [mbr_rows[i % len(mbr_rows)][0][1] for i in range(mbr_size)]
            else:
                parents = ([row for row, _ in _ranked(data, pilot)[:1]]
                           + [row for row, _ in _ranked(data, mbr)[:3]])
                if not parents:
                    break
                picks = [parents[int(rng.integers(len(parents)))] for _ in range(mbr_size)]
                recipes = [_perturb(rng, lab, _recipe_of(p), step) for p in picks]
                clones = [p[1] for p in picks]

            if not run(_rows(lab, mbr, clones, recipes)):
                break
            continue

        if lab.can_run(screen):
            ranked = _clone_ranking(data, lab) or list(lab.celltypes)
            wells = [ranked[i % len(ranked)] for i in range(plate_size)]
            temperature, ph, glucose, glutamine = [rng.uniform(low, high) for low, high in lab.bounds[:4]]
            if not run(lab.plate(wells, temperature, ph, glucose, glutamine)):
                break
            continue

        break

