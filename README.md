# When Block Averages Fail

**Renormalization and Training in Tree-Coupled Swarms**

Ronak Patel · Avon Labs · ronak@avonlabs.com

Read the [paper](paper/main.pdf) or inspect the [LaTeX source](paper/main.tex).
The experiment asks when an average can replace a block of agents and how much it costs to learn a policy after compression.

## What the results cover

* For finite discounted kernels, the exact lifted one-step residual gives a cumulative value bound and a derivative bound for a common policy parameter. Averaging and optimizing can fail to commute.
* For a positive linear tree with balanced link asymmetry, the worst-case response lost by observing bottom means alone is exactly epsilon times kappa times (bg) to the power L. A median of the path weights gives the optimal mean-based predictor for larger blocks.
* The training example is a one-stage team with a shared price. It starts with every action and fitted coefficient at zero. The tree and sign features are known. The learner gets independent noisy scalar gradients at selected leaves. A single fitted intercept can recover a response invisible to bottom means.
* For fixed expected risk, the shared design uses order log N scalar queries. The balanced unrestricted fit uses order N. Both have logarithmic parallel arithmetic depth. Writing all actions takes linear work. The comparison depends on parameter sharing and scalar access. It establishes no general speedup for arbitrary multi-agent reinforcement learning.

## Reproduce

The program uses Python, NumPy, SymPy and Matplotlib. Put Tectonic, Poppler's pdfinfo and pdftotext, qpdf and sha256sum on the executable search path. Alternatively set the TECTONIC environment variable to the compiler executable. A populated Tectonic bundle cache permits offline compilation. All numerical inputs and seeds are included.

The tested versions were Python 3.14.8, NumPy 2.5.5, SymPy 1.14.0, Matplotlib 3.11.2, Tectonic 0.17.0 and qpdf 12.4.2. Use the same package versions, TeX bundle and fonts for byte comparisons. PDF encoding and floating-point details can change across environments.

Run from the repository root in a clean checkout.

```sh
sha256sum -c SHA256SUMS.txt
python scripts/verify_and_run.py
git diff --exit-code -- SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

The program regenerates the data, vector figures, paper and manifest. It checks all printed numerical tables against the computed values, verifies references, PDF integrity, authorship, title and page count, and scans source, output text, PDF metadata and expanded PDF objects for excluded identifiers. The manifest covers the public source and outputs apart from itself. The build cache and transient logs are excluded. Do not disable Python assertions.

## Reading the outputs

* [Results](data/results.json) include the Bellman and gradient tests, block susceptibility calculations and nine training settings. Each uses 4,096 batches. The flat fit uses its own samples. The two shared fits use identical readings.
* [Transition](figures/transition.pdf) shows analytic response curves. Complete swarms were simulated at 16, 64 and 256 agents. [Training](figures/training.pdf) shows empirical risks and theoretical predictions.
* In each training row, delta is the root signal. Exact and empirical risks are twice the excess team cost, with se the theoretical standard error of the empirical mean. The acceptance target applies to expected risk. The six-standard-error replay check is a regression guard.
* Query counts are scalar observations. Work counts exclude query generation and count scalar additions, subtractions and scalings. The shared work field counts the fast transform. The tree work field counts the alternative bottom-up reduction on occupied prefixes. Both exclude the separate deployment additions. Depth includes deployment, assumes concurrent reads and excludes sampling.
* [Verification code](scripts/verify_and_run.py) checks the two shared implementations against direct matrix multiplication. The finite checks supplement the general proofs and make no claim of research priority.
