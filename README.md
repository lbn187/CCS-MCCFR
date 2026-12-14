# CCS-MCCFR: Correlated Chance Sampling for Monte Carlo CFR

Code for the AAAI-27 paper *Correlated Chance Sampling for Monte Carlo
Counterfactual Regret Minimization* (Boning Li, Yu Chen, Longbo Huang).
Extended version: https://arxiv.org/abs/2607.27035

Standard MCCFR draws an independent outcome every time it visits a chance
node. CCS-MCCFR gives each concrete chance node `c` its own randomly shifted
Weyl sequence

    u_n = (phi_c + n * g) mod 1,   phi_c ~ U[0, 1),   g = (sqrt(5) - 1) / 2,

advances it on every visit for the whole run, and maps `u_n` to an outcome
through the quantile map of the chance distribution. Each draw keeps the
correct distribution, and the outcome frequencies at a node converge at rate
O(log(N+1)/N) instead of N^{-1/2}. The change is a few lines in the chance
branch of the solver and adds no hyperparameters.

## Files

- `ccs_mccfr/samplers.py`: the i.i.d. sampler and the CCS sampler.
- `ccs_mccfr/solver.py`: External Sampling MCCFR (subclass of OpenSpiel's
  `ExternalSamplingSolver`) whose chance branch calls the sampler.
- `run.py`: run a solver to a node-touch budget and print exploitability.
- `tests/`: unit tests for the sampler.

## Usage

    pip install -r requirements.txt
    python run.py --game leduc_poker --sampler ccs --touches 1500000 --seed 0
    python run.py --game leduc_poker --sampler iid --touches 1500000 --seed 0

Use the same `--seed` for both samplers to obtain a paired comparison. Any
OpenSpiel game string works for `--game`, e.g. `kuhn_poker`,
`liars_dice(dice_sides=6)`, or
`turn_based_simultaneous_game(game=goofspiel(num_cards=4,points_order=random,imp_info=True))`.

To use CCS in your own solver, replace the chance draw with

```python
from ccs_mccfr import make_sampler
sampler = make_sampler("ccs")
idx = sampler.sample_index(state.history_str(), probs)
```

## Citation

```bibtex
@inproceedings{li2027correlated,
  title={Correlated Chance Sampling for Monte Carlo Counterfactual Regret Minimization},
  author={Li, Boning and Chen, Yu and Huang, Longbo},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

MIT. See `LICENSE`.
