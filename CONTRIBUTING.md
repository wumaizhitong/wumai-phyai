# Contributing

Thanks for helping. Bug reports with a small recording that shows the problem
are the most useful; please make sure you are allowed to share it.

## Development setup

```bash
python3 -m venv .venv
.venv/bin/pip install ".[test,video]"
```

Run the tests from this folder; they use the source files
here. The `wumai-phyai` command uses the installed copy, so after changing the
code run the `pip install` line again before trying the command. An editable
install (`pip install -e`) does not work: the files are installed under the
package name `wumai_phyai`, which an editable install does not create.

## Tests

```bash
.venv/bin/python -m unittest -q test_ts_check test_fixtures test_result test_readers test_lerobot_dataset
```

The tests write their own synthetic MCAP recordings with known faults
(`make_mcap_fixtures.py`), so they need no downloads. A new check or reader
needs a test with a recording whose correct result is known.

When a change alters the generated recordings or the check results, regenerate
the shipped samples and their reference results (`test_fixtures.TestSamples`
fails until you do):

```bash
.venv/bin/python make_mcap_fixtures.py --samples samples
.venv/bin/wumai-phyai check samples/good --declare samples/good/declare.yaml --no-pdf --out samples/reference/good
.venv/bin/wumai-phyai check samples/faulty --no-pdf --out samples/reference/faulty
```

## Commits

- Sign off every commit: `git commit -s` (Developer Certificate of Origin,
  https://developercertificate.org/). No CLA.
- Subject line: one sentence on what changed, about 72 characters at most.
  Details go in the body as short bullet points.
- Do not commit datasets, tokens, or recordings that show people.

## Licence

By contributing you agree that your code is released under Apache-2.0, and
documentation under CC BY 4.0, as described in the README.
