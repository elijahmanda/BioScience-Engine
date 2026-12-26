# Contributing

The software is proprietary, so ask before you run or change it. See [LICENSE](LICENSE).

```bash
pip install -e ".[dev,dl]"
bio data get huh7              # once: real movies for the accuracy floors, else those tests skip
pytest -n auto
ruff check . && ruff format --check . && mypy

cd frontend
npm ci
npm test                       # unit tests
npm run build                  # rebuilds the committed app; commit the result
npm run e2e                    # drives the real app in a browser
```

To work on the interface, run `BIO_TOKEN=dev bio app --no-browser` and, in `frontend`,
`BIO_TOKEN=dev npm run dev`.

`python tools/build_demo.py` builds the view-only online demo into `site/`.

Huh7 sequence 02, HeLa and GOWT1 are held out. Score them, but never tune anything on them. Change an accuracy number
in the README only from a fresh `bio benchmark`.
