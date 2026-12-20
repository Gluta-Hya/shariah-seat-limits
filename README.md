# Replication code: How Many Boards Should a Shariah Scholar Sit On?

[![DOI](https://zenodo.org/badge/github/1504873511.svg)](https://doi.org/10.5281/zenodo.25466546)

Code for the working paper *How Many Boards Should a Shariah Scholar Sit On?* by Athaillah Farrel Inandra (Universitas Pelita Harapan).

The script solves the certifier's problem in Section 4 of the paper. For each portfolio size $n$ it evaluates the symmetric payoff

$$V(l,n) = nr\left[1 - s(l^{*} - l)\right] - n\,d(l) - \theta\left[1 - \left(1 - p(l)\right)^{n}\right](nr + \Phi)$$

on a grid of 400,001 points over $l \in [0,1]$ and records the global maximiser. Because the payoff is not concave, the reported solutions are global maximisers, not roots of the first-order condition.

Functional forms (Appendix A): $l^{*} = 1$, $r = 1$ (so $\Phi$ is the ratio $\Phi/r$), $d = 0$, $s(x) = x^{k}/k$ with $k = 2$ at the baseline, and $p(l) = 1 - e^{-\lambda l}$. Baseline parameters: $\lambda = 0.18$, $\theta = 0.42$, $\Phi/r = 0$. Capacity function $\kappa(n) = 0.045\,n$.

## Running

Python 3.9 or later.

```
pip install -r requirements.txt
python seat_limits_model.py            # prints every number quoted in Section 4
python seat_limits_model.py --figure   # also writes figure1.png
```

The run takes about ten seconds. `expected_output.txt` holds the printed output for comparison, and `figure1.png` is Figure 1 of the paper.

## Files

`seat_limits_model.py` is the model, the numerical checks and the figure. `expected_output.txt` is the reference output. `figure1.png` is Figure 1. `CITATION.cff` and `.zenodo.json` hold the citation metadata.

## Citation

Please cite the archived version through its Zenodo DOI (see the badge or the "Cite this repository" button on GitHub).

## License

MIT. See `LICENSE`.
