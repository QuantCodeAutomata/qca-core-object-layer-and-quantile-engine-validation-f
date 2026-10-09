# Lambda-Quantile Core Object Layer and Quantile Engine Validation

Exact, reproducible validation of Lambda-quantiles — a generalisation of
classical quantiles introduced by replacing the constant threshold α with a
measurable function Λ : ℝ → [0,1].

Two functionals are implemented and validated throughout:

- **Q⁻_Λ(F)** = inf { x ∈ ℝ : F(x) ≥ Λ(x) }  (left Lambda-quantile)
- **Q⁺_Λ(F)** = inf { x ∈ ℝ : F(x) > Λ(x) }  (right Lambda-quantile)

## Repository structure

```
.
├── core/                 # Core mathematical objects (library-agnostic)
│   ├── functions.py      # Lambda function classes (piecewise const/linear, etc.)
│   ├── cdfs.py           # CDF classes (Dirac, Bernoulli, Uniform, piecewise)
│   ├── quantiles.py      # Q⁻ and Q⁺ exact computation engine
│   └── properties.py     # Property checkers: right-lsc, lsc, BV, std. repr.
├── experiments/          # Section-level theorem validations
│   ├── section2_preliminaries.py     # Lemmas 2.3–2.5: finiteness & attainment
│   ├── section3_reconstruction.py    # Lemmas 3.2, Props 3.3 & 3.5, Ex. 3.4
│   ├── section4_aggregation.py       # Prop. 4.1, Example 4.2
│   ├── section5_weak_continuity.py   # Theorems 5.1 & 5.2
│   ├── section6_cxls_elicitability.py # Props. 6.1 & 6.5, Thms. 6.4 & 6.7
│   ├── section7_mixture_representation.py # Thm. 7.1, Cor. 7.3, Prop. 7.4
│   └── section8_ordinal_covariance.py   # Thms. 8.7 & 8.10, Exs. 8.6 & 8.8
├── tests/
│   ├── test_core.py         # Unit tests for core modules
│   └── test_experiments.py  # Integration tests for each theorem/lemma
├── data/                 # (empty – no market data needed; all objects are synthetic)
├── src/                  # (empty – core logic lives in core/)
├── results/
│   └── RESULTS.md        # Experiment findings and summary metrics
├── README.md
└── .gitignore
```

## Design principles

| Layer | Technology |
|---|---|
| Exact arithmetic | `fractions.Fraction` (all quantile computations) |
| Symbolic verification | `sympy` (piecewise algebra, integration) |
| Tabular summaries | `pandas` |
| Visualisation | `matplotlib` |
| Tests | `pytest` |

No market data or external APIs are used.  Every Λ and F is defined
analytically as an exact piecewise function.

## Key implementation decisions

- **Exact crossing detection**: `_get_crossing_points` enumerates all candidate
  x values (atoms of F, breakpoints of Λ, and interval endpoints) and tests the
  weak/strict inequality in separate code paths — never collapsed to a tolerance.
- **Extended-real outputs**: `+∞` and `−∞` are represented as Python
  `math.inf` floats; the engine falls back to these only when the candidate set
  is exhaustively found to be empty or one-sided.
- **Generalised CDF fallback**: CDFs not of `UniformCDF` type (e.g.
  `MixtureCDF`, `TransformedCDF`) are handled via a linear-segment path that
  queries `get_breakpoints()` and `left_limit()` directly.
- **`TransformedCDF.left_limit`**: implemented as
  `F.left_limit(g⁻¹(x))`, valid because g (strictly increasing, continuous)
  implies g⁻¹ is continuous, so the limit commutes with composition.

## Running the experiments

```bash
# Install dependencies (all pre-installed in the container)
# Run tests
pytest tests/ -q

# Run individual experiment sections
python -m experiments.section2_preliminaries
python -m experiments.section3_reconstruction
python -m experiments.section4_aggregation
python -m experiments.section5_weak_continuity
python -m experiments.section6_cxls_elicitability
python -m experiments.section7_mixture_representation
python -m experiments.section8_ordinal_covariance
```

## Test suite

```
80 passed in < 1s
```

All 80 tests cover:
- Core unit tests (functions, CDFs, quantiles, properties)
- Section-level theorem regression tests (pass/fail checks against exact
  expected values from the paper)
