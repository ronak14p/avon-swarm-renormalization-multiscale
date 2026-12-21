"""Rebuild the finite experiments, proofs' checks, figures, paper and manifest."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
CACHE = ROOT / ".cache"
for sub in ("tmp", "mpl"):
    (CACHE / sub).mkdir(parents=True, exist_ok=True)
os.environ.update(MPLCONFIGDIR=str(CACHE / "mpl"), TMPDIR=str(CACHE / "tmp"),
                  SOURCE_DATE_EPOCH="1704067200", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", TZ="UTC")
import hashlib
import json
import math
import re
import subprocess
import sys
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

AUTHOR = "Ronak Patel (Avon Labs)"
TITLE = "When Block Averages Fail: Renormalization and Training in Tree-Coupled Swarms"
SEED, REPS = 24681357, 4096
B, K, EPS, SIGMA, RHO, TARGET = 4, .5, .5, .5, 1., 1/16
SIGNS = np.array([-1., -1., 1., 1.])
GAINS = (.5, 1., 1.5)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=2e-11)


def symbolic():
    g, b, k, e, gamma, d = sp.symbols("g b k e gamma d", positive=True)
    x = sp.Symbol("x", real=True)
    q = b*g
    block = g*b/2*((1+k)*(x+e)+(1-k)*(x-e))
    assert sp.expand(block - q*(x+k*e)) == 0
    assert sp.solve(q-1, g) == [1/b]
    assert sp.solve(q*x-x, x) == [0] and (q*x-x).subs(g, 1/b) == 0
    assert sp.simplify(d+gamma*d/(1-gamma)-d/(1-gamma)) == 0
    a, t = sp.symbols("a t")
    I = sp.eye(4)
    U = sp.Matrix([[1, 0], [1, 0], [0, 1], [0, 1]])
    C = U.T/2
    P = a*I+(1-a)*sp.ones(4)/4
    Q = a*sp.eye(2)+(1-a)*sp.ones(2)/2
    for expr in (C*P*U-Q, P*U-U*Q, C*P-Q*C):
        assert expr.applyfunc(sp.simplify).is_zero_matrix
    # Exact inverse and noise trace for a small coupled system.
    J = sp.ones(4)/4
    assert ((I+t*J)*(I-t/(1+t)*J)-I).applyfunc(sp.simplify).is_zero_matrix
    assert sp.simplify(sp.trace(I-t/(1+t)*J)-3-1/(1+t)) == 0
    return dict(critical_g="1/b", reduced_field=str(sp.factor(block)),
                fixed_fields="0 if bg != 1; all real if bg = 1",
                symbolic_identities=True)


def maps(n, b):
    U = np.repeat(np.eye(n//b), b, axis=0)
    return U.T/b, U


def norm(A):
    return float(np.linalg.norm(A, np.inf))


def bellman():
    rng = np.random.default_rng(SEED)
    n, gamma, p = 64, .8, .37
    radius = 1/(1-gamma)
    P = rng.random((2, n, n))
    P /= P.sum(axis=2, keepdims=True)
    r = rng.uniform(-1, 1, (2, n))
    # Include an exact self-similar stochastic kernel at each size.
    rows, total, grad_total, lift = [], 0., 0., np.eye(n)
    pi = np.array([1-p, p])

    def evaluate(P, r):
        M, f = pi @ P.reshape(2, -1), pi @ r
        M = M.reshape(len(f), -1)
        A = np.eye(len(f))-gamma*M
        v = np.linalg.solve(A, f)
        dv = np.linalg.solve(A, r[1]-r[0]+gamma*(P[1]-P[0])@v)
        return M, f, v, dv

    def maximum(P, r):
        v = np.zeros(r.shape[1])
        for _ in range(200):
            v = (r+gamma*P@v).max(0)
        return v

    _, _, v0, dv0 = evaluate(P, r)
    optimal = maximum(P, r)
    base_P, base_r = P, r
    while n > 1:
        C, U = maps(n, B)
        m = n//B
        fixed = lambda j: .6*np.eye(j)+.4*np.ones((j, j))/j
        close(C@fixed(n)@U, fixed(m))
        close(fixed(n)@U, U@fixed(m))
        close(C@fixed(n), fixed(m)@C)
        # A nonsymmetric product family also has exact forward closure.
        factor = np.roll(np.eye(B), 1, axis=1)
        product = np.kron(fixed(m), factor)
        close(product@U, U@fixed(m))
        close(C@product, fixed(m)@C)
        Q, s = C@P@U, r@C.T
        close(Q, (C@lift.T*(n/len(lift)))@base_P@lift@U)
        close(s, base_r@(lift@U)/((len(lift)//n)*B))
        M, f, v, dv = evaluate(P, r)
        A, h, w, dw = evaluate(Q, s)
        dr, DP = r-s@U.T, P@U-U@Q
        row = abs(dr)+gamma*radius*abs(DP).sum(2)
        action, i = np.unravel_index(row.argmax(), row.shape)
        z = np.sign(DP[action, i])*radius*(np.sign(dr[action, i]) or 1)
        delta = float(row.max())
        close(abs(dr[action, i]+gamma*DP[action, i]@z), delta)
        reverse_matrix = C@M-A@C
        reverse = gamma*radius*norm(reverse_matrix)
        witness = radius*np.sign(reverse_matrix[abs(reverse_matrix).sum(1).argmax()])
        close(norm(C@(f+gamma*M@witness)-h-gamma*A@C@witness), reverse)
        test = rng.uniform(-radius, radius, n)
        assert norm(C@(f+gamma*M@test)-h-gamma*A@C@test) <= reverse+1e-12
        value = delta/(1-gamma)
        D = (norm(s[1]-s[0])+gamma*norm(Q[1]-Q[0])*radius)/(1-gamma)
        derivative = (norm(dr[1]-dr[0])+gamma*norm(DP[1]-DP[0])*radius
                      + gamma*norm(P[1]-P[0])*value
                      + gamma*norm(M@U-U@A)*D)/(1-gamma)
        de, dF, F = dr[1]-dr[0], DP[1]-DP[0], M@U-U@A
        envelope = abs(de)+gamma*(radius*abs(dF).sum(1)+D*abs(F).sum(1))
        i = int(envelope.argmax())
        orientation = np.sign(de[i]) or 1
        z = radius*np.sign(dF[i])*orientation
        u = D*np.sign(F[i])*orientation
        fine_update = r[1]-r[0]+gamma*((P[1]-P[0])@U@z+M@U@u)
        coarse_update = s[1]-s[0]+gamma*((Q[1]-Q[0])@z+A@u)
        close(norm(fine_update-U@coarse_update), envelope.max())
        close((np.eye(n)-gamma*M)@(dv-U@dw),
              de+gamma*(dF@w+(P[1]-P[0])@(v-U@w)+F@dw))
        total += value
        grad_total += derivative
        lift = lift@U
        opt = maximum(Q, s)
        opt_gap = norm(optimal-lift@opt)
        greedy = (s+gamma*Q@opt).argmax(0)
        labels = (lift@greedy).astype(int)
        idx = np.arange(len(labels))
        fitted = np.linalg.solve(np.eye(len(labels))-gamma*base_P[labels, idx],
                                 base_r[labels, idx])
        policy_loss = norm(optimal-fitted)
        assert policy_loss <= 2*total+1e-10
        assert max(norm(v-U@w), norm(v0-lift@w), opt_gap) <= total+1e-10
        assert norm(v-U@w) <= value+1e-10 and norm(dv-U@dw) <= derivative+1e-10
        assert norm(dv0-lift@dw) <= grad_total+1e-10
        rows.append(dict(n=n, delta=delta, reverse=reverse, value_gap=norm(v0-lift@w),
                         optimal_gap=opt_gap, bound=total, derivative_gap=norm(dv0-lift@dw),
                         derivative_bound=grad_total, lifted_policy_loss=policy_loss,
                         derivative_step_defect=float(envelope.max())))
        n, P, r = m, Q, s
    # Equality simultaneously at all scales, including the derivative.
    y = sum(np.tile(np.repeat(SIGNS, B**j), B**(2-j)) for j in range(3))/3
    close(norm(y/(1-gamma)), radius)
    close(norm((abs(y)+y)/(1-gamma)), 2*radius)
    close(norm(np.maximum(y, 0)/(1-gamma)), radius)
    for _ in range(3):
        C, U = maps(len(y), B)
        close(norm(y-U@C@y), 1/3)
        y = C@y
    close(y, 0)
    rewards = np.array([[1, 0], [0, 1]])
    close(rewards.max(0).mean()-rewards.mean(1).max(), .5)
    return dict(levels=rows, sharp_value=radius, sharp_derivative=radius, sharp_policy_loss=2*radius, max_gap=.5)


def propagate(x, q):
    while len(x) > 1:
        x = q*(x.reshape(-1, B)@(1+K*SIGNS))/B
    return x.item()


def grouping():
    rows = []
    for r in (1, 2, 4):
        weights = np.ones(1)
        for _ in range(r):
            weights = np.kron(weights, 1+K*SIGNS)
        median = np.median(weights)
        robust = np.abs(weights-median).mean()
        raw = np.abs(weights-1).mean()
        u = np.ones(len(weights))
        u[weights.argsort()[:len(weights)//2]] = -1
        close(u.mean(), 0)
        close(propagate(u, 1.), robust)
        close(propagate(np.sign(weights-1), 1.)-np.sign(weights-1).mean(), raw)
        rows.append(dict(b=B**r, median=float(median), susceptibility=float(robust),
                         naive=float(raw)))
    for q, expected in zip(GAINS, [256, 16, 1]):
        feasible = [row["b"] for row in rows if EPS*q**4*row["susceptibility"] <= .3]
        assert max(feasible, default=1) == expected
    return rows


def auxiliary_checks():
    # Independent scale defects, asymmetric kernels and model misspecification.
    rng = np.random.default_rng(SEED+2)
    gains, defects = rng.uniform(.1, 1.6, (2, 5))
    error = 0.
    for gain, defect in zip(gains, defects):
        error = gain*error+defect
    close(error, sum(d*np.prod(gains[i+1:]) for i, d in enumerate(defects)))
    for q in GAINS:
        weights = q*(1+K*SIGNS)/B
        close(weights.sum(), q)
        close(weights@SIGNS/q, K)
        row = np.ones(1)
        for depth in range(1, 5):
            row = np.kron(row, weights)
            close(row@row, (B*(q/B)**2*(1+K**2))**depth)
            x = rng.uniform(-EPS, EPS, len(row))
            close(propagate(x, q), row@x)
            blank = np.repeat(x.reshape(-1, B).mean(1), B)
            assert abs(propagate(x-blank, q)) <= EPS*K*q**depth+1e-12
    for L in (2, 3, 4):
        N = B**L
        C, U = maps(N, B)
        a = rng.normal(size=N)
        y = rng.normal(size=N)
        close(C@(y-a-RHO*a.mean()), C@y-C@a-RHO*(C@a).mean())
        z = C@a
        close(y-U@z-RHO*(U@z).mean()-U@(C@y-z-RHO*z.mean()), y-U@C@y)
        def objective(x, field):
            return .5*np.mean(x*x)+.5*RHO*x.mean()**2-np.mean(x*field)
        close(objective(U@z, y), objective(z, C@y))
        X = np.column_stack([SIGNS[(np.arange(N)//B**j)%B] for j in reversed(range(L))])
        Z = hadamard(2**L.bit_length())[:, :L+1]
        probe = ((Z[:, 1:] > 0)*2) @ B**np.arange(L-1, -1, -1)
        h = y-y.mean()-X@(X.T@y/N)
        bias = Z.T@h[probe]/len(Z)
        fit = deploy(bias[None, :])[0]
        close(2*(objective(fit, h)-objective(h, h)),
              h@h/N+bias[0]**2/(1+RHO)+bias[1:]@bias[1:])
    return True


def hadamard(m):
    H = np.ones((1, 1))
    while len(H) < m:
        H = np.block([[H, H], [H, -H]])
    return H


def walsh(v):
    z = v.copy()
    k = 1
    while k < z.shape[1]:
        pairs = z.reshape(len(z), -1, 2, k)
        a, b = pairs[:, :, 0].copy(), pairs[:, :, 1].copy()
        pairs[:, :, 0], pairs[:, :, 1] = a+b, a-b
        k *= 2
    return z


def bottom_up(indices, observations, L):
    """Collect a signed total per tree level, sending only occupied subtree sums."""
    ids = indices.copy()
    partial = observations.copy()
    coef = np.zeros((len(observations), L+1))
    work = 0
    for depth in range(L, 0, -1):
        coef[:, depth] = partial@SIGNS[ids % B]
        parents = np.unique(ids//B)
        work += len(ids)-1 + len(ids)-len(parents)
        partial = np.column_stack([partial[:, ids//B == j].sum(1) for j in parents])
        ids = parents
    close(ids, [0])
    coef[:, 0] = partial[:, 0]
    return coef/len(indices), work


def deploy(coef):
    x = coef[:, :1]/(1+RHO)
    for a in coef[:, 1:].T:
        x = (x[:, :, None]+a[:, None, None]*SIGNS).reshape(len(x), -1)
    return x


def experiments():
    rng = np.random.default_rng(SEED+1)
    rows = []
    c = 1/(1+RHO)
    for L in (2, 3, 4):
        N = B**L
        m = 2**L.bit_length()
        H = hadamard(m)
        X = np.column_stack([SIGNS[(np.arange(N)//B**j)%B] for j in reversed(range(L))])
        indices = ((H[:, 1:L+1] > 0)*2) @ B**np.arange(L-1, -1, -1)
        close(X[indices], H[:, 1:L+1])
        close(H.T@H, m*np.eye(m))
        close(X.T@X, N*np.eye(L))
        close(X.mean(0), 0)
        mu = np.array([.7, -.45, .3, -.2])[:L]
        # Check the exact RG elimination of each finest action contrast.
        y0 = X@mu
        for j in reversed(range(L)):
            blocks = y0.reshape(-1, B)
            close(blocks@SIGNS/B, mu[j])
            y0 = blocks.mean(1)
        close(y0, 0)
        t = math.ceil(SIGMA**2*(N-1+c)/(N*TARGET))
        k = math.ceil(SIGMA**2*(L+c)/(m*TARGET))
        n = k*m
        flat_work = N*(t+2)
        shared_work = m*(k-1)+m*int(math.log2(m))+L+1
        edges = B*(N-1)//(B-1)
        for q in GAINS:
            field = EPS*X[:, -1]
            delta = propagate(field, q)
            close(delta, EPS*K*q**L)
            if q > 1:
                assert c*delta**2 >= TARGET
            else:
                k0 = math.ceil(SIGMA**2*L/(m*(TARGET-c*delta**2)))
                assert L*SIGMA**2/(m*k0)+c*delta**2 <= TARGET
                assert k0 == 1 or L*SIGMA**2/(m*(k0-1))+c*delta**2 > TARGET
            close(propagate(-field, q), -delta)
            close(propagate(np.repeat(field.reshape(-1, B).mean(1), B), q), 0)
            y = X@mu+delta
            optimum = y-(1-c)*y.mean()
            close(optimum+RHO*optimum.mean(), y)
            # Query negative gradients at zero. Same scalar oracle for both designs.
            flat = y+rng.normal(0, SIGMA, (REPS, N, t)).mean(2)
            flat -= (1-c)*flat.mean(1, keepdims=True)
            obs = y[indices]+rng.normal(0, SIGMA, (REPS, m, k)).mean(2)
            coef = walsh(obs)[:, :L+1]/m
            close(coef, obs@H[:, :L+1]/m)
            tree_coef, tree_work = bottom_up(indices, obs, L)
            close(tree_coef, coef)
            tree_work += m*(k-1)+L+1
            assert len(np.unique(indices)) == m
            corrected = deploy(coef)
            coef[:, 0] = 0
            naive = deploy(coef)
            close(naive, coef[:, 1:]@X.T)
            result = dict(N=N, L=L, g=q/B, q=q, delta=delta, m=m, repeats=k,
                          flat_queries=N*t, shared_queries=n, flat_work=flat_work,
                          shared_work=shared_work, tree_work=tree_work, deployment_adds=edges,
                          shared_depth=math.ceil(math.log2(k))+int(math.log2(m))+1+L,
                          flat_depth=math.ceil(math.log2(t))+1+int(math.log2(N))+2)
            for name, trained, exact, variance in (
                    ("flat", flat, (N-1+c)*SIGMA**2/(N*t),
                     2*(N-1+c*c)*(SIGMA**2/(N*t))**2),
                    ("corrected", corrected, (L+c)*SIGMA**2/n,
                     2*(L+c*c)*(SIGMA**2/n)**2),
                    ("naive", naive, L*SIGMA**2/n+c*delta**2,
                     2*L*(SIGMA**2/n)**2)):
                diff = trained-optimum
                loss = (diff**2).mean(1)+RHO*diff.mean(1)**2
                se = math.sqrt(variance/REPS)
                assert abs(loss.mean()-exact) < 6*se
                if name != "naive" or q < 1:
                    assert exact <= TARGET
                result[name] = dict(exact=exact, empirical=float(loss.mean()), se=se)
            rows.append(result)
    return rows


def figures(rows):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#88959e",
                         "text.color": "#152c41", "axes.labelcolor": "#152c41",
                         "xtick.color": "#365063", "ytick.color": "#365063",
                         "legend.frameon": False, "lines.linewidth": 1.8})
    teal, blue, red = "#007b73", "#35578c", "#b44820"
    colors = [teal, blue, red]

    def save(fig, name, title):
        for ax in fig.axes:
            ax.grid(axis="y", color="#dce4e8", linewidth=.65)
            ax.set_axisbelow(True)
        fig.savefig("figures/"+name+".pdf", metadata={"Author": AUTHOR, "Title": title,
                    "CreationDate": None, "ModDate": None, "Creator": "Matplotlib"})
        plt.close(fig)

    f, (a, d) = plt.subplots(1, 2, figsize=(7, 2.85), layout="constrained")
    levels = np.arange(1, 13)
    for q, color, marker in zip(GAINS, colors, "os^"):
        a.plot(levels, EPS*K*q**levels, color=color, marker=marker, ms=3.4,
               label=f"q = {q:g}")
    a.set(yscale="log", xlabel="Tree depth L", ylabel="Absolute root error",
          xticks=[1, 3, 6, 9, 12])
    a.legend(loc="lower left", fontsize=8)
    a.set_title("A    Coherent contrast", loc="left", weight="bold", fontsize=10)
    gs = np.linspace(.1, .4, 241)
    for l, color in zip([2, 4, 8], colors):
        d.plot(gs, (B*gs)**l, color=color, label=f"L = {l}")
    d.set(yscale="log", xlabel="Coupling g", ylabel="Error / initial contrast amplitude")
    d.axvline(1/B, color="#70808b", lw=.9, ls="--")
    d.scatter([1/B], [1], color="#152c41", zorder=5, s=18)
    d.legend(loc="lower right", fontsize=8)
    d.set_title("B    Crossing at g = 1/4", loc="left", weight="bold", fontsize=10)
    save(f, "transition", "Propagation of a discarded sibling contrast")

    f, axs = plt.subplots(1, 3, figsize=(7, 2.9), sharey=True, layout="constrained")
    for a, q in zip(axs, GAINS):
        part = [r for r in rows if r["q"] == q]
        a.axhline(TARGET, lw=.9, ls="--", color="#737a80")
        for name, color, marker in zip(["flat", "corrected", "naive"], [blue, teal, red], "so^"):
            a.plot([2, 3, 4], [r[name]["exact"] for r in part], color=color, label=name)
            a.errorbar([2, 3, 4], [r[name]["empirical"] for r in part],
                       yerr=[2*r[name]["se"] for r in part], color=color, marker=marker,
                       mfc="white", mew=1, ms=4, capsize=2, lw=.8, ls="none")
        a.set(yscale="log", xticks=[2, 3, 4], xticklabels=["16", "64", "256"],
              xlabel="Agents", ylim=(.033, 1.1), xlim=(1.8, 4.2))
        a.set_title(f"q = {q:g}", weight="bold", fontsize=10)
    axs[0].set_ylabel("Twice excess cost")
    axs[0].legend(loc="upper left")
    axs[0].set_yticks([.04, .0625, .1, .2, .4, .8], ["0.04", "1/16", "0.1", "0.2", "0.4", "0.8"])
    save(f, "training", "Training risk from zero across three coupling regimes")


def command(*args):
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True).stdout


def compile_and_check():
    # Use bundled TeX fonts only, isolating host font discovery.
    fontroot = CACHE / "fontroot"
    fontroot.mkdir(exist_ok=True)
    (fontroot / "fonts.conf").write_text("<fontconfig></fontconfig>\n")
    os.environ.update(FONTCONFIG_SYSROOT=str(fontroot), FONTCONFIG_FILE="/fonts.conf")
    try:
        log = command(os.environ.get("TECTONIC", "tectonic"), "-Z", "deterministic-mode",
                      "--keep-logs", "paper/main.tex").decode()
    except subprocess.CalledProcessError as exc:
        print(exc.stdout.decode())
        raise
    print(log.strip())
    final = Path("paper/main.log").read_text()
    assert not re.search(r"undefined|Rerun to get|Overfull|Underfull|multiply defined|LaTeX Warning", final, re.I)
    assert "warning:" not in log.lower() and "error:" not in log.lower()
    pdf = "paper/main.pdf"
    info = command("pdfinfo", pdf).decode()
    pages = int(re.search(r"Pages:\s+(\d+)", info)[1])
    assert 12 <= pages <= 15 and TITLE in info
    first = command("pdftotext", "-f", "1", "-l", "1", pdf, "-").decode()
    assert all(x in first for x in ("Ronak Patel", "Avon Labs", "ronak@avonlabs.com"))
    for path in [Path(pdf), *Path("figures").glob("*.pdf")]:
        assert re.search(r"Author:\s+"+re.escape(AUTHOR)+r"\s*\n", command("pdfinfo", path).decode())
        assert b"??" not in command("pdftotext", path, "-")
        command("qpdf", "--check", path)
    return pages


def check_tables(result):
    tex = "".join(Path("paper/main.tex").read_text().split())
    def verify(*values):
        token = "&".join(map(str, values))+chr(92)*2
        assert token in tex, token
    for row in result["training"]:
        if row["q"] == GAINS[0]:
            m, k = row["m"], row["repeats"]
            verify(row["N"], f"$({m},{k})$", *(str(row["flat_"+key])+"/"+str(row["shared_"+key])
                   for key in ("queries", "work", "depth")), row["deployment_adds"])
        verify(row["N"], *("/".join(f"{row[method][field]:.5f}".lstrip("0")
                                    for field in ("empirical", "exact"))
                           for method in ("flat", "corrected", "naive")))
    for q in GAINS:
        verify(f"{q/B:.3f}", q, *(f"{row['delta']:.6f}" for row in result["training"]
                                if row["q"] == q))
    for row in result["grouping"]:
        verify(row["b"], f"{row['median']:g}", row["susceptibility"], row["naive"])
    for row in result["bellman"]["levels"]:
        verify(row["n"]//B, *(f"{row[key]:.3f}" for key in ("delta", "value_gap", "optimal_gap",
                                      "bound", "derivative_gap", "derivative_bound")))


def audit():
    # Construct exclusions from fragments so this source is itself auditable.
    fragments = [("/", "home", "/"), ("/", "mnt", "/d/"), ("oma", "rchy"),
                 ("box", "small"), ("si", "cloud"), ("ronak", "14p", "@gmail.com")]
    forbidden = [re.escape("".join(v).encode()) for v in fragments]+[b"D"+b"-0[0-9]{3}"]
    pattern = re.compile(b"|".join(forbidden), re.I)
    files = sorted(p for p in Path(".").rglob("*") if p.is_file()
                   and not {".cache", ".git", "__pycache__"}.intersection(p.parts)
                   and p.name != "SHA256SUMS.txt" and p.suffix not in {".log", ".aux", ".out"})
    manifest = []
    for p in files:
        data = p.read_bytes()
        pieces = [data]
        if p.suffix == ".pdf":
            pieces += [command("pdftotext", p, "-"), command("pdfinfo", p),
                       command("qpdf", "--qdf", "--object-streams=disable", p, "-")]
        for piece in pieces:
            assert not pattern.search(piece.replace(b"\0", b"")), p
        manifest.append(f"{hashlib.sha256(data).hexdigest()}  {p.as_posix()}\n")
    Path("SHA256SUMS.txt").write_text("".join(manifest))
    print(command("sha256sum", "-c", "SHA256SUMS.txt").decode().strip())


def main():
    if not __debug__:
        sys.exit("Run without optimization so all checks execute.")
    result = dict(seed=SEED, replications=REPS, b=B, kappa=K, epsilon=EPS, sigma=SIGMA,
                  rho=RHO, target=TARGET, symbolic=symbolic(), bellman=bellman(),
                  grouping=grouping(), auxiliary=auxiliary_checks(), training=experiments())
    check_tables(result)
    Path("data/results.json").write_text(json.dumps(result, sort_keys=True, indent=2,
                                                     allow_nan=False)+"\n")
    figures(result["training"])
    pages = compile_and_check()
    audit()
    print(f"PASS: {pages} pages, {len(result['training'])} training settings, privacy scan clean")


if __name__ == "__main__":
    main()
