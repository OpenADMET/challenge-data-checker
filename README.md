# challenge-data-checker

[![Tests](https://github.com/OpenADMET/challenge-data-checker/actions/workflows/tests.yml/badge.svg)](https://github.com/OpenADMET/challenge-data-checker/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22780114.svg)](https://doi.org/10.5281/zenodo.22780114)

A command-line tool and Python API that audits machine learning benchmarking
datasets (train/test splits) for chemical data leakage, duplicates, and data
quality issues. It can also check a single dataset on its own, and search a
local ChEMBL release for whether a blinded test set's measurements are
already public. Built for sequential processing of datasets up to ~10,000
molecules.

## Features

- Loads train/test data from `.csv`, `.tsv` (optionally gzipped, e.g.
  `.tsv.gz`) or `.parquet` files, local or hosted remotely (HuggingFace Hub
  or any other URL), with fuzzy SMILES column matching (falls back to
  case-insensitive and common alias matching, e.g. `standardized_smiles`,
  `structure`, `smi`).
- Parses every SMILES with RDKit, with optional tautomer standardisation, and
  computes canonical SMILES, InChIKey, and a stereo-blind Morgan fingerprint.
  A SMILES that fails to parse is reported with RDKit's own message and a
  likely root cause: `empty`, `control_characters`, `truncated`,
  `placeholder`, `markush`, `stoichiometry_text`, `valence`,
  `kekulisation`, `ring_closure`, `processing` or `other`. A value that only
  parses once surrounding whitespace is stripped (e.g. a CXSMILES with a
  leading space) is kept and flagged. Warnings RDKit logs while parsing a
  valid SMILES (e.g. conflicting double-bond directions, so that bond's
  stereo is dropped) are flagged too. A SMILES with a control character
  inside it, such as an embedded newline, is treated as a failure: RDKit
  would otherwise silently read only the part before it.
- **Train-test leakage**: exact matches on raw SMILES, canonical SMILES,
  InChIKey, or any configured identifier column. Stereoisomers and
  racemate/enantiomer pairs (same InChIKey connectivity block, different
  stereo) are reported separately as stereo-only overlap.
- **Public-source search**: the `public-search` command asks whether a
  blinded test set is *already public*, by looking it up in a local ChEMBL
  release. A test compound merely appearing in ChEMBL is not leakage, so a
  finding needs a public record that measures the challenge's own endpoint.
  Salt forms are matched through ChEMBL's `molecule_hierarchy`, and
  stereochemistry differences through the InChIKey connectivity block. The
  report cites the release it searched, so it can be reproduced.
- **Tanimoto similarity fallback**: bulk pairwise Tanimoto comparison between
  every train/test fingerprint pair (via RDKit's `BulkTanimotoSimilarity`) to
  catch near-duplicates. Pairs already reported as an exact or stereo-only
  match are skipped.
- **Internal duplicates**: repeated values within a single split (train-only
  or test-only), per representation (including stereoisomers and
  racemate/enantiomer pairs, via the InChIKey connectivity block) and per
  identifier column.
- **Inconsistent SMILES**: flags a structure written as two or more
  different SMILES strings, and which files use which form, a sign that the
  data went through different processing pipelines.
- **Identifier namespace checks**: flags an identifier that maps to more than
  one structure, or a compound that's given more than one identifier, within
  the same identifier column. Each identifier conflict is classified as
  `salt_form`, `stereo`, `tautomer` or `different_compound` (with the
  highest Tanimoto similarity between the structures), and only
  `different_compound` blocks. A compound with several identifiers is
  found even when its salt form or stereo annotation differs between rows.
  Identifier values are compared with surrounding whitespace stripped. Values that differ only in case or
  `-`/`_` are flagged as near-duplicates. Rows whose SMILES didn't parse are
  related back to the identifier as well: an identifier with a valid
  structure in some rows and a broken SMILES in others is flagged, and an
  empty SMILES whose identifier has exactly one structure elsewhere is
  reported as resolvable (with the candidate structure).
- **Quality filters**: multi-fragment entries are split by what they are:
  - **salt or solvate:** a parent compound plus known counterions or
    solvents, drawn either ionic or neutral (e.g. `.[Cl-]` or `.Cl`, TFA,
    mesylate, esylate, isethionate, triflate, maleate, citrate, hydrates,
    common crystallisation solvents),
    and possibly further copies of the parent, as in a 2:1 salt
  - **multi-component:** two or more distinct unrecognised compounds of at
    least `multi_component_min_heavy_atoms` heavy atoms, e.g. two drugs
    concatenated by a spreadsheet error
  - **homodimer without counterion:** `X.X`, a 2:1 salt with its acid
    stripped
  - **other mixtures:** anything else with several fragments

  The parent is the largest fragment that isn't a known counterion or
  solvent, neutralised, so a large counterion such as pamoate is never
  mistaken for the compound. Separately flagged:
  - entries whose formal charges don't sum to zero, such as a carboxylate
    whose cation was stripped (zwitterions and nitro groups are neutral and
    aren't flagged)
  - entries containing a metal
  - entries with undefined stereochemistry: unspecified stereocentres
    (including ring cis/trans and sulfoxides) or stereo double bonds, which
    leave it ambiguous whether the compound is a racemate, unknown, or had
    its stereo lost in a pipeline
  - suspicious tiny fragments that look like stripped degradation
    artefacts (e.g. a bare cyanide left over from a failed preprocessing
    pipeline); common small molecules such as methanol, ethanol,
    acetonitrile and dichloromethane are allowlisted and not flagged
- Prints a scannable summary dashboard to stdout and writes a detailed report
  (JSON or plain text) with exact row indices, file paths, and pairwise
  similarity scores for every flagged issue.

## Installation

Requires Python 3.12 or newer. Supported versions and dependency ranges are at
least as wide as [SPEC 0](https://scientific-python.org/specs/spec-0000/)
recommends. CI tests Python
3.12–3.15 with the newest dependencies, and Python 3.12 with the lowest
versions `pyproject.toml` allows (pandas 2.2, numpy 1.26, RDKit 2024.03).

Install into any environment with pip:

```bash
pip install -e ".[parquet,test,remote]"
```

For development, the conda environment pins exact versions of every
dependency and tool (it's what CI's lint and type-check job uses):

```bash
conda env create -f environment.yml
conda activate challenge-data-checker
pip install -e ".[parquet,test,remote]"
```

The `parquet` extra pulls in `pyarrow` (only needed if your data files are
`.parquet`); the `test` extra pulls in `pytest`/`pytest-cov` for development;
the `remote` extra pulls in `huggingface_hub`/`requests` (only needed if a
`train_files`/`test_files` entry is a URL — see below).

## Usage

```bash
challenge-data-checker path/to/config.toml               # audit a train/test split
challenge-data-checker check --config check.toml         # check one dataset
challenge-data-checker public-search --config public.toml  # search ChEMBL for a test set
```

The audit is the default command; `check` and `public-search` are described
under [Checking a single dataset](#checking-a-single-dataset) and
[Searching public data sources](#searching-public-data-sources). Add
`-v`/`--verbose` for debug-level logging (e.g. to see every identifier
column warning).

Exit codes, so CI can gate on the result:

| Code | Meaning |
|---|---|
| `0` | `PASS`, or `WARN` (flagged findings only) |
| `1` | The run couldn't start or finish: configuration, input or usage error |
| `2` | `FAIL` (blocking findings), or `WARN` when run with `--strict` |

Pass `--strict` to also fail on flagged (`WARN`) findings.

### Configuration file

```toml
[paths]
train_files = ["data/train_hub.csv"]
test_files = ["data/test_blind.csv"]
report_output = "reports/leakage_audit_report.json"

[columns]
smiles_column = "SMILES"
identifier_columns = ["compound_id", "external_reg_no"]

[settings]
tautomer_standardisation = false     # default false
strip_salts = true                   # default true (also compare salt-stripped parents)
identifier_case_insensitive = false  # default false (case-only id differences only WARN)
multi_component_min_heavy_atoms = 6  # default 6 (size of a fragment counted as a compound)
max_train_test_similarity = 1.0      # default 1.0 (Tanimoto threshold, inclusive)
fp_radius = 2                        # default 2 (Morgan fingerprint radius)
fp_n_bits = 2048                     # default 2048 (Morgan fingerprint bit length)
report_format = "json"               # default "json"; also accepts "txt"
```

- `paths.train_files` / `paths.test_files`: one or more `.csv`, `.tsv`,
  `.csv.gz`, `.tsv.gz` or `.parquet` files (local paths and/or URLs, freely
  mixed), pooled together into a single training/test set respectively.
- `columns.smiles_column`: resolved per file — exact match first, then
  case-insensitive, then an alias match. Aliases in order of preference:
  `smiles`, `canonical_smiles`, `standardized_smiles`, `standardised_smiles`,
  `std_smiles`, `isomeric_smiles`, `cxsmiles`, `smi`, `structure`,
  `molecule`, `mol`. If a file has several, the earliest one is used.
  Falling back to an alias match logs a warning (naming any alias columns
  passed over) and is recorded per file under
  `config.resolved_smiles_columns` in the report, since it means a
  different column than configured is being audited.
- `columns.identifier_columns`: optional. A column missing from one file logs
  a warning and is simply skipped for that file's rows, without crashing.
- `settings.strip_salts`: also compare each molecule's parent compound, with
  known counterions and solvents stripped and charges neutralised, so a salt
  in one pool matches its free base or another salt form in the other (e.g.
  `CCN(CC)CC.Cl` in train and `CCN(CC)CC` in test). Matches are reported as
  salt-form-only overlap and as `parent_inchikey` duplicates within a pool.
  On by default; set `false` to compare only the structures as drawn.
- `settings.identifier_case_insensitive`: identifier values always have
  surrounding whitespace stripped before comparison (` CPD-1` and `CPD-1`
  are the same identifier, and the padded value is flagged). With this set
  to `true`, values that differ only in letter case are also the same
  identifier. Otherwise they, and values differing only in `-`/`_` (e.g.
  `Molport-1` vs `MolPort_1`), are reported as near-duplicate identifiers
  (WARN), since they may be genuinely different IDs in an inconsistent
  scheme.
- `settings.max_train_test_similarity`: pairs with Tanimoto similarity **>=**
  this threshold are flagged (excluding pairs already reported as an exact,
  salt-form-only or stereo-only match).
- `settings.report_format`: `"json"` for machine-readable output, or `"txt"`
  for a human-readable plain-text rendering of the same findings. If omitted,
  it's inferred from `report_output`'s extension — `.txt` implies `"txt"`,
  anything else implies `"json"` — so you rarely need to set it explicitly.
  Set it to override that inference (e.g. write JSON to a `.txt` path).

Unknown sections and keys are errors rather than silently ignored: a
mistyped section (e.g. `[thresholds]` instead of `[settings]`) or key (e.g.
`tautomer_standardization`) stops the run before any check executes, naming
the unknown section or key and suggesting the closest valid name when there
is one. This applies to audit, check and public-search configs alike, so a
setting can't fall back to its default without you noticing.

### Remote data sources

Any `train_files`/`test_files` entry can be a URL instead of a local path —
useful for a blinded test set hosted on HuggingFace Hub or in a private
GitHub repo:

```toml
[paths]
train_files = ["data/train_hub.csv"]
test_files = [
    "https://huggingface.co/datasets/<org>/<dataset>/resolve/main/test_blinded.csv",
    "https://raw.githubusercontent.com/<org>/<repo>/<ref>/test_blinded.csv?token=<TOKEN>",
]
```

- A `huggingface.co/datasets/.../resolve/.../...` or `.../blob/.../...` URL
  (as copied from the Hub's "Files" tab, or a Hub download link) is fetched
  via `huggingface_hub`, which also caches it locally by repo/revision.
  Requires the `remote` extra. For a private/gated dataset, set the `HF_TOKEN`
  environment variable or run `huggingface-cli login` beforehand — there is
  no token field in the config.
- Any other `http(s)://` URL (e.g. a GitHub raw-content link) is downloaded
  directly. Requires the `remote` extra. For a private repo, include a valid
  access token in the URL itself, the same way you would in a browser.
- A failed download (bad URL, missing/expired token, network error) raises a
  clear error before any audit checks run.

### Python API

For interactive use (e.g. a Jupyter notebook), call `audit()` directly instead
of writing a TOML config — every setting is a keyword argument, and
`train`/`test` each accept a single data file path or URL (see
[Remote data sources](#remote-data-sources)), a single DataFrame, or a list
mixing any of these:

```python
import pandas as pd
from challenge_data_checker import audit

train_df = pd.read_csv("data/train_hub.csv")
test_df = pd.read_csv("data/test_blind.csv")

report = audit(
    train=train_df,
    test=test_df,
    identifier_columns=["compound_id", "external_reg_no"],
    max_train_test_similarity=0.95,
)
```

`report` is the same dict written to `report_output` by the CLI. All
`[settings]` keys are available as keyword arguments (`smiles_column`,
`identifier_columns`, `tautomer_standardisation`, `strip_salts`,
`identifier_case_insensitive`, `multi_component_min_heavy_atoms`,
`max_train_test_similarity`,
`fp_radius`, `fp_n_bits`). `report_output`/`report_format` work the same way
as in the config file, except both are optional: omit `report_output` to skip
writing a file entirely and only get the dict back. Pass `print_report=False`
to suppress the stdout dashboard (e.g. in a notebook loop over many configs).

Data sources can be mixed freely, e.g. `train=[train_df, "data/extra.csv"]`.
In the report, an in-memory DataFrame is labelled
`<in-memory dataframe #N (R rows)>` (by its position in the list) wherever a
file path would otherwise appear.

### Checking a single dataset

To check one dataset on its own, without a train/test split (e.g. before
splitting, publishing or accepting it), use `check`. It runs every check
that doesn't need a split: unparseable SMILES, duplicates, identifier
consistency and the quality flags. It uses the same severity tiers and exit
codes as the audit. Duplicates within the dataset are flagged (WARN), as in
a training set, since the checker can't know whether it will be scored.
There are three equivalent ways to run it:

```bash
# Flags
challenge-data-checker check --files data/raw_a.csv data/raw_b.tsv \
    --smiles-column SMILES --identifier-columns compound_id \
    --report-output reports/check.json

# A TOML file
challenge-data-checker check --config check.toml
```

```python
from challenge_data_checker import check

report = check(["data/raw_a.csv", "data/raw_b.tsv"], identifier_columns=["compound_id"])
```

A check config has the same layout as an audit config, except that `[paths]`
takes `files` instead of `train_files`/`test_files`, and `report_output` is
optional:

```toml
[paths]
files = ["data/dataset.csv"]
report_output = "reports/check_report.json"   # optional

[columns]
smiles_column = "SMILES"
identifier_columns = ["compound_id"]

[settings]
tautomer_standardisation = false
strip_salts = true
```

Every flag maps to one TOML key (`--strip-salts`/`--no-strip-salts`,
`--tautomer-standardisation`, `--identifier-case-insensitive`,
`--multi-component-min-heavy-atoms`, `--report-format`). `--config` can't be
combined with them. Settings that only make sense for a split
(`max_train_test_similarity`, `fp_radius`, `fp_n_bits`) are rejected in a
check config. Passing an audit config to `check`, or a check config to the
audit, is an error that tells you which command to use. The report has
`"mode": "check"`, and its rows are in the pool `"dataset"`.

### Searching public data sources

A blind challenge's test set can already be public without the organisers
knowing: the measurements may have been published and curated into ChEMBL.
`public-search` looks the test set up in a **local** ChEMBL release and
reports what it finds.

A local release is used rather than the REST API for two reasons. The test
set is the one thing a blind challenge means to keep secret, and sending its
InChIKeys to a public endpoint discloses exactly that. And a release number
makes the report reproducible: a live query against a database that changes
underneath you can be repeated but not reproduced. Only `sqlite3` from the
standard library is needed, so this adds no dependency.

Presence in ChEMBL is **not** a finding. Most drug-like compounds appear
somewhere, so presence is reported as a count ("N of M test rows present")
and a list, while a finding needs a public record measuring the challenge
endpoint. Say what that endpoint is with at least one of
`assay_chembl_ids`, `target_chembl_ids` or `target_names`.

```bash
challenge-data-checker public-search --config public.toml

# or entirely with flags
challenge-data-checker public-search --test-files data/blinded_test.csv \
    --chembl-sqlite /data/chembl_37.db --target-chembl-ids CHEMBL340 \
    --standard-types IC50 Ki --report-output reports/public.json
```

```python
from challenge_data_checker import search_public

report = search_public("data/blinded_test.csv", chembl_sqlite="/data/chembl_37.db",
                       target_chembl_ids=["CHEMBL340"], standard_types=["IC50", "Ki"])
```

```toml
[paths]
test_files = ["data/blinded_test.csv"]
report_output = "reports/public_search.json"   # optional

[columns]
smiles_column = "SMILES"
identifier_columns = ["compound_id"]

[settings]
strip_salts = true          # also match a compound by its salt-stripped parent

[public_search]
chembl_sqlite = "/data/chembl_37/chembl_37_sqlite/chembl_37.db"
target_chembl_ids = ["CHEMBL340"]        # CYP3A4; a match is blocking
assay_chembl_ids = []                    # specific assays; a match is blocking
target_names = ["CYP3A4"]                # resolved by name/gene symbol; flagged
standard_types = ["IC50", "Ki", "Inhibition"]
target_types = ["SINGLE PROTEIN"]        # what target_names may resolve to (default)
match_connectivity = true                # also match ignoring stereochemistry (default)
```

ChEMBL releases are downloaded from the
[EBI FTP site](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/)
as `chembl_<N>_sqlite.tar.gz` (about 6 GB, 30 GB unpacked). ChEMBL 26 or
newer is needed.

How a match is tiered depends on both how the structure matched and how
strong the endpoint evidence is:

| Structure match | Endpoint evidence | Finding type | Tier |
|---|---|---|---|
| InChIKey, or salt-stripped parent | a configured assay or target ID | `public_assay_overlap` | FAIL |
| InChIKey connectivity block | a configured assay or target ID | `public_assay_stereo_overlap` | WARN |
| any | target resolved from a name, plus an allowed `standard_type` | `public_target_type_overlap` | WARN |

An activity ChEMBL marks as never measured is not a finding either: with
no numeric value, a `standard_text_value` or `activity_comment` of "Not
Determined", "Not tested", "Inconclusive" or "Could not be calculated"
means the endpoint was looked at, not measured, so no answer is exposed.
That is the only thing skipped. A number always counts, even beside one of
those comments: PubChem depositions mark a fitted potency "Inconclusive".
A text result counts too: ChEMBL holds categorical outcomes such as "Not
active" in `standard_text_value` with no number beside them, and a
compound reported inactive against the challenge's endpoint is an answer
and a leak like any other.

ChEMBL's two curation flags on an activity are reported, not acted on. A
`data_validity_comment` such as "Potential transcription error" means the
number may be wrong, which is no reason to hide the leak - a wrong number
in a public paper still unblinds the compound - so the finding stands with
the flag shown beside it. A `potential_duplicate` row is a repeat citation
of an earlier paper's measurement; it stays a finding too, but is left out
of the `by_document` counts, since crediting a review for the work it cites
inflates exactly the share a reviewer acts on.

Only a named assay or target on an exact or salt-form structure match
blocks. Resolving a target from a name is a guess, and a connectivity-only
match may be a deliberate stereo split, so both are flagged for a human
instead. This is the audit's [rule 3](#severity-tiers) applied to a public
source. Use
`--strict` to make flagged findings fail too.

The report has `"mode": "public_search"`. Alongside the findings it carries
`by_document`, which groups findings by their ChEMBL document: a single
paper covering a large share of the test set is the strongest unblinding
signal there is.

`target_names` resolves to single-protein targets only unless
`target_types` widens it. In ChEMBL 37 the gene symbol `CYP3A4` resolves to
the single protein CHEMBL340 and also to three protein families, the
broadest being every cytochrome P450 (CHEMBL4523986). Matching those would
flag a CYP2D6 measurement recorded against the family as a CYP3A4 leak.

Whatever each name resolved to is recorded in the report as
`resolved_targets`, and shown in the summary, so a complex or family that
came in through a shared protein component is visible rather than left to
be inferred from the findings. A name that matched nothing is listed too,
since that search could only ever pass.

`match_connectivity` is **on** by default. Undefined or differing
stereochemistry is one of the two leakage modes seen in practice, so a test
set drawn flat still has to match a ChEMBL entry drawn with its
stereocentres; a match on connectivity alone is flagged (WARN), while an
exact match, stereochemistry included, blocks (FAIL). The lookup is a range
scan of ChEMBL's index on `standard_inchi_key`, not a table scan, so it
costs little. Turn it off with `match_connectivity = false` or
`--no-match-connectivity`.

#### Choosing how to name the endpoint

Look up where the endpoint's data lives in the release before configuring.
`standard_types` only filters `target_names` matches: a configured
`target_chembl_ids` entry matches **every** activity on that target,
whatever its type. That suits a single-protein target such as hERG
(`CHEMBL240`). Most ADME and cell-based endpoints are filed under broad
targets instead, such as `CHEMBL612558` ("ADMET"), "Plasma", "Liver
microsomes", a cell line or "NON-PROTEIN TARGET", which hold every kind of
measurement, so naming one by ID would flag any record on it. Resolve those
by name and restrict the type instead, which gives flagged (WARN) findings:

```toml
[public_search]
target_names = ["ADMET", "Plasma"]       # target_dictionary.pref_name matches too
target_types = ["ADMET", "TISSUE"]
standard_types = ["PPB", "Fu"]
```

Even then, a finding says that a public record measures the same target,
not the same protocol: a broad type such as `CL` also covers in-vivo
clearance, `Papp` covers Caco-2 as well as MDCK, and the species is not
filtered. Read each activity's `assay_description`, `standard_units` and
`organism` before calling it a leak. A test set is usually structures only,
so a finding can also land on a compound the challenge never measured for
that endpoint, which exposes nothing.

A clean search covers one ChEMBL release only. PubChem depositions ChEMBL
didn't import, benchmark collections such as TDC, and supplementary data
are not searched.

### Using it from an AI agent

[`skills/challenge-data-checker/SKILL.md`](skills/challenge-data-checker/SKILL.md)
is an [Agent Skills](https://agentskills.io) file. It teaches an agent when
and how to run the checker, which pre-processing steps it can't do itself
(e.g. trimming batch IDs to parent IDs), and how to triage the findings into
a verdict: ground-truth leak, test-set membership disclosure, or expected
noise.

## Output

### Severity tiers

Every finding is either **blocking** (`FAIL`: the split shouldn't be released
as is) or **flagged** (`WARN`: a human should check it). The overall status
is `FAIL` if anything is blocking, `WARN` if anything is flagged, and `PASS`
otherwise. Four rules decide the tier:

1. Chemistry errors always FAIL, in both pools.
2. Data-curation issues depend on the pool: WARN in train (a training set
   may combine sources or hold replicates the user has to resolve), FAIL in
   test (the test set must be scoreable ground truth).
3. Exact leakage is FAIL; non-exact leakage is WARN.
4. Heuristic quality flags are WARN.

| Finding | Train | Test | Train/test |
|---|---|---|---|
| Unparseable SMILES | FAIL | FAIL | |
| Same structure written as different SMILES strings (e.g. different processing pipelines) | | | WARN |
| Exact overlap (raw / canonical SMILES, InChIKey) | | | FAIL |
| Same parent compound, different salt form (`strip_salts`) | | | FAIL |
| Identifier overlap | | | FAIL |
| Same connectivity, different stereochemistry | | | WARN |
| Tanimoto similarity ≥ threshold | | | WARN at the default `1.0`; FAIL if you lower it |
| Duplicate structure, salt form or identifier | WARN | FAIL | |
| Duplicate stereoisomer (e.g. racemate and enantiomer) | WARN | WARN | |
| One identifier → several different compounds | | | FAIL |
| One identifier → salt-form, stereo or tautomer variants of one compound | | | WARN |
| One compound (any salt form or stereo) → several identifiers | | | WARN |
| Identifier with surrounding whitespace; near-duplicate identifiers (case or `-`/`_` only) | | | WARN |
| Identifier with valid and unparseable SMILES; empty SMILES resolvable via its identifier | | | WARN (the unparseable rows themselves still FAIL) |
| Homodimer without counterion | FAIL | FAIL | |
| Salt or solvate, contains metal, multi-component, other mixtures, net formal charge ≠ 0 (missing counterion), suspicious fragments, undefined stereochemistry | WARN | WARN | |
| SMILES that only parses after stripping whitespace; RDKit parse warnings | WARN | WARN | |

Counts are of distinct problems and rows, not of checks that fired: a
duplicate seen through raw SMILES, canonical SMILES and InChIKey is one
finding. The report's `summary.status`, `summary.blocking` and
`summary.flagged` give the status and the per-tier counts (`findings`,
`rows`, and a breakdown `by_type`).

**stdout**: a colour-coded (via [rich](https://github.com/Textualize/rich))
summary dashboard with row counts, unparseable SMILES, a findings-by-severity
table, and one table per check category (leakage, internal duplicates,
identifier namespace issues, quality filters): green checkmarks for clean
results, red crosses for blocking findings, yellow warning signs for flagged
ones. It ends with an overall PASS / WARN / FAIL banner.

**Report file** (written to `paths.report_output`, in the format chosen by
`settings.report_format`): the full detail behind every summary count,
including exact row indices, source file paths, and similarity scores for
every flagged finding.

- `"json"` — a single machine-readable JSON document, suitable for
  programmatic parsing or diffing between runs.
- `"txt"` — the same information as readable, indented plain text (config,
  summary dashboard, then one section per check with each finding tagged
  `[FAIL]` or `[WARN]` and its rows rendered as
  `[pool] file (row N): 'raw_smiles'` lines), suitable for a human to scan or
  paste into an issue/PR.

## Development

```bash
pytest                       # run the test suite
black src tests              # format
ruff check src tests         # lint
mypy src                     # type check
pydoclint src                # docstring style/consistency check
```

The chemistry helpers (parsing, standardisation, counterion and solvent
recognition) live in this package rather than coming from
`openadmet.toolkit`. That's deliberate: the checker's salt and parent
handling is tuned for leakage detection and differs from the toolkit's
general-purpose standardisation, and keeping it here keeps the
dependencies light for a standalone tool.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full contribution workflow, including
how we use the [Developer Certificate of Origin](https://developercertificate.org/)
and our policy on AI-assisted contributions.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). See [`CHANGELOG.md`](CHANGELOG.md)
for release history, and [`CITATION.cff`](CITATION.cff) if you use this tool in
your work.

## Citing

If this template supports work you publish, please cite it — see [`CITATION.cff`](CITATION.cff) or GitHub's "Cite this repository" button.

## Acknowledgements

We would like to thank our funders for their support of OpenADMET, in particular ARPAH, Radial (part of the Astera Institute (https://ror.org/00ydx1s47)), Schrödinger Inc, and the Gates Foundation.  We would also like to thank our partners Enamine, HuggingFace, OpenEye, CDD Vault, Discovery Life Sciences, and the beamline staff at NSLS-II for their support. 

This work is supported by the Advanced Research Projects Agency for Health (ARPA-H) under AVOID-OME, and Award Number 1AY1AX000035. The contents are those of the authors. They may not reflect the policies of the Department of Health and Human Services or the U.S. government. The content is solely the responsibility of the authors and does not necessarily represent the official views of the Advanced Research Projects Agency for Health.
