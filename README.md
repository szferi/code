# szferi.com — simulation & analysis code

Reproducible Python behind the simulations and analyses in posts on
[szferi.com](https://szferi.com). Each directory matches one post's slug. This repository is
**code only** — no article text, rendered figures, or source PDFs.

Every script here runs a genuine simulation or analysis; purely illustrative or
schematic figure generators are kept in the private source repository and are not
mirrored. The canonical source is that private content repository; this public
mirror is synced automatically when a post is published.

## Posts

This list is generated: a post appears here when it is published and its scripts opt in,
and disappears when they stop. Nothing in this file is maintained by hand.

_No companion code is currently published._

## Running

```sh
pip install -r requirements.txt          # numpy + matplotlib
python learning-without-a-finish-line/drift.py   # writes the .svg next to the script
```

or, with [uv](https://docs.astral.sh/uv/), no install step:

```sh
uv run --with numpy --with matplotlib python learning-without-a-finish-line/drift.py
```

Set `FIG_PNG=1` to also emit a PNG preview. Outputs (`*.svg`, `*.png`) are
git-ignored.

## Licence

MIT — see [LICENSE](LICENSE).
