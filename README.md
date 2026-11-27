# The Dog Game: Nash-DQN, graded against the exact answer

**Live site:** https://samvedvivek.github.io/dog-game-nash-dqn/

Two houses share one dog. Each round, red and blue each pick a spot in the yard, and the dog moves to a weighted average of the two picks. Each player scores minus the squared distance from the dog to its own house. The question: can a learning method find the equilibrium **without being told the rules**, and how close does it get?

![The live site](screenshots/website.png)

## What's here

| File | What it is |
|---|---|
| `index.html` | The live visualiser (also the GitHub Pages site). Pick who plays each side, drag the players, the dog or the houses to any spot, and watch the Nash-DQN learn each game live. |
| `dog_game.py` | Everything in one Python script: the game, the exact Nash, MMD, the Nash-DQN, exploitability grading, the inertia check, all figures, and an interactive window. Needs only numpy and matplotlib. |
| `dog_game_figures/` | The figures the script produces. |

## Run it

```bash
pip install -r requirements.txt
python3 dog_game.py              # analysis and figures, then the live window
python3 dog_game.py --live       # just the live window
python3 dog_game.py --no-live    # just the analysis and figures
python3 dog_game.py --quick      # fast run with fewer test games
```

Figures are written to `dog_game_figures/` next to the script. The live window needs a screen. To view the website locally, open `index.html` in a browser.

## The game

```
dog'   = w0 × dog + (1 − w0) × (w × red_pick + (1 − w) × blue_pick)
payoff = − (distance from the dog to your house)²
```

`w` is how strongly the dog listens to red; `w0` is the dog's inertia (0 means none). Each player's best pick has a closed form, `clip((house − (1 − w) × other) / w, 0, 1)`, so the exact Nash equilibrium is known. It is usually a tug of war: each player pulls from its far corner, unless its house is close enough to the middle to place the dog exactly. Rosen (1965) guarantees it is unique.

## How the Nash-DQN works

1. **Learn the payoff table.** Three small networks (inputs: the two picks; outputs: the two payoffs) learn from rewards of random practice rounds. They are never told the formula. Their tables are averaged.
2. **Find the equilibrium on it with MMD** (Magnetic Mirror Descent, Sokota et al., ICLR 2023). Each player holds a plan over 49 grid spots; each step it leans towards spots that score well against the other's plan, while a magnet pulls it back towards an even spread. The magnet is weakened from 0.3 to 0.012.
3. **Purify:** pure best responses on the learned table until neither player moves.
4. **Refine:** each player climbs its own learned payoff anywhere in the square, off the grid.
5. **Grade** by **exploitability** in the true continuous game (Lanctot et al., 2017): how much the two players together could still gain by switching to a best response. 0 means exact Nash.

## Results

30 random games (random houses and `w`), each upgrade added on top of the last:

| Stage | Mean exploitability | Median | Worst |
|---|---|---|---|
| Original Nash-DQN (ReLU, 20 units, plain SGD) | 0.0700 | 0.0515 | 0.427 |
| + purification | 0.0544 | 0.0325 | 0.427 |
| + Adam, tanh, 2 layers of 32 | 0.0017 | 0.0008 | 0.010 |
| + 3 networks averaged | 0.0015 | 0.0005 | 0.010 |
| + continuous refinement | **0.0006** | **0.0001** | **0.006** |

The upgrades use only standard network parts, nothing specific to this game:

- **Adam** gives each weight its own step size, so the network learns completely in the same training time.
- **tanh** makes the learned payoff smooth like the real one, so each player's peak lands in the right place.
- **Averaging 3 networks** cancels mistakes that differ between networks. It only pays off once the network is good; averaging plain ReLU networks barely helps, because they all make the same mistake.
- **Refinement** frees the answer from the 7 × 7 grid.

## Honest notes

- **What MMD contributes here.** In the dog game, once the network is good, a simple best response plus refinement reaches the same accuracy as MMD (0.00007 against 0.00006 mean exploitability). Each player's best spot barely depends on the other, so nothing loops. MMD matters in games where players must mix and best responses chase each other in circles: in rock paper scissors, best response loops forever (exploitability 2.0) while MMD settles exactly (0.0). It is in the pipeline as the solver that keeps working in such games, such as soccer.
- **Inertia (Q19).** Without inertia, holding your Nash spot is optimal from every dog position. With inertia, it is optimal from the centre start in the corner setups, but **not from every starting position**: if the dog starts beyond your house, pulling it back pays (up to 33% in the tested setups), and an interior setup gains even from the centre. So the fixed Nash action is not a Markov perfect equilibrium once the dog has inertia. `dog_game.py` checks this exactly by value iteration from every dog position.

## References

- Sokota et al., "A Unified Approach to Reinforcement Learning, Quantal Response Equilibria, and Two-Player Zero-Sum Games", ICLR 2023. [arXiv:2206.05825](https://arxiv.org/abs/2206.05825)
- Casgrain, Rindress and Jaimungal, "Deep Q-Learning for Nash Equilibria: Nash-DQN", 2022. [arXiv:1904.10554](https://arxiv.org/abs/1904.10554)
- Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning", NeurIPS 2017.
- Anschel, Baram and Shimkin, "Averaged-DQN: Variance Reduction and Stabilization for Deep Reinforcement Learning", ICML 2017.
- McKelvey and Palfrey, "Quantal Response Equilibria for Normal Form Games", 1995.
- Rosen, "Existence and Uniqueness of Equilibrium Points for Concave N-Person Games", 1965.

## License

MIT, see [LICENSE](LICENSE).
