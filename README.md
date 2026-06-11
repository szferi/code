# szferi.com — figure & simulation code

Reproducible Python behind the figures and simulations in posts on
[szferi.com](https://szferi.com). Each directory matches one post's slug; the scripts that
run a genuine simulation are noted below. This repository is **code only** — no
article text, rendered figures, or source PDFs.

The canonical source is a private content repository; this public mirror is
synced automatically when a post is published.

## Posts

- **[learning-data-schedule](https://szferi.com/learning-data-schedule)** — `drift.py`, `forgetting.py`, `spectrum.py`
- **[learning-supervision](https://szferi.com/learning-supervision)** — `collapse.py`, `spectrum.py`

The genuine simulations are `*/drift.py` (online-vs-retrain under concept drift)
and `*/collapse.py` (neural collapse vs. the supervision signal); the other
scripts draw illustrative or schematic figures.

## Running

```sh
pip install -r requirements.txt          # numpy + matplotlib
python learning-data-schedule/drift.py   # writes the .svg next to the script
```

or, with [uv](https://docs.astral.sh/uv/), no install step:

```sh
uv run --with numpy --with matplotlib python learning-data-schedule/drift.py
```

Set `FIG_PNG=1` to also emit a PNG preview. Outputs (`*.svg`, `*.png`) are
git-ignored.

## Licence

MIT — see [LICENSE](LICENSE).
