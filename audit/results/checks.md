numpy 2.6.0
## ruff check . --exclude audit
exit 0
All checks passed!
## ruff format --check . --exclude audit
exit 0
108 files already formatted
## mypy src
exit 0
Success: no issues found in 40 source files
## pytest -q --cov=recon --cov-report=term
exit 0
src/recon/extraction/refine.py                      62      0   100%
src/recon/extraction/relu.py                        84      5    94%
src/recon/extraction/settings.py                    23      2    91%
src/recon/extraction/verify.py                      56      0   100%
src/recon/inference/__init__.py                      2      0   100%
src/recon/inference/mlp.py                         165     13    92%
src/recon/linalg.py                                  7      0   100%
src/recon/observation/__init__.py                    2      0   100%
src/recon/observation/oracle.py                     23      2    91%
src/recon/relations/__init__.py                      3      0   100%
src/recon/relations/builder.py                      26      5    81%
src/recon/relations/diagnostics.py                  29      3    90%
--------------------------------------------------------------------
TOTAL                                             1967    259    87%
175 passed in 45.37s
## recon experiment replay artifacts/reports/mvp-2.1-baseline
exit 0
recorded: numpy 2.6.0, blas scipy-openblas 0.3.34.481.7, cpu Intel(R) Xeon(R) Processor @ 2.10GHz, openblas_coretype Haswell, machine x86_64, platform Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39
current : numpy 2.6.0, blas scipy-openblas 0.3.34.481.7, cpu INTEL(R) XEON(R) PLATINUM 8573C, openblas_coretype Haswell, machine x86_64, platform Linux-7.0.0-1024-azure-x86_64-with-glibc2.43
environment differs in: cpu, platform (chaotic stages may differ)
compared 180 metric values: worst relative deviation 0.00e+00 (direct seed 0 train_mse), median 0.00e+00
budgets and counts: 0 mismatches

replay matches the recorded run within relative tolerance 1e-06
## python scripts/make_figures.py
exit 0
docs/figures/fig1_relu_extraction.png
docs/figures/fig2_orientation.png
docs/figures/fig3_deep_extraction.png
## git status --porcelain docs/figures
exit 0
 M docs/figures/fig1_relu_extraction.png
 M docs/figures/fig2_orientation.png
 M docs/figures/fig3_deep_extraction.png
