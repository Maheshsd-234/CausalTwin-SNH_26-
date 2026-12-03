# CausalTwin SNH '26 Engineering Rules
1. Zero External Paid APIs: Everything must run 100% locally in Python and React with zero OpenAI/paid API keys.
2. True Causality Only: Never fake causal graphs with Pearson correlation or random numbers. Use real structural causal equations, `causal-learn` (PC / LiNGAM), `dowhy` (`do`-calculus & refutation tests), and `scipy.optimize`.
3. Clean Code: Keep all Python and React files concise, modular, and free of redundant comments.
4. Verification Required: After building each module, run automated tests in the terminal and verify the live UI in the browser preview before marking tasks complete.