# ADR 0004: DVC tracks raw data only; Google Drive remote with own OAuth client

- Status: accepted (13 Dec 2026)

## Context
`creditcard.csv` is 150 MB: too big for Git, but every model must be traceable to its data.
Budget is zero. DVC's shared Google OAuth app is blocked by Google.

## Decision
- `dvc add data/raw/creditcard.csv` (md5 e90efcb83d69faf99fcab8b0255024de). Processed splits are
  not tracked: `python -m sentinel.data.split` rebuilds them deterministically.
- Remote `gdrive` (default) = a private Google Drive folder. Own OAuth "Desktop app" client; its ID
  and secret live only in `.dvc/config.local` (git-ignored).
- `pyopenssl>=25` installed over PyDrive2's stale `<=24.2.1` pin (crash: `GEN_EMAIL` with
  cryptography 50).

## Consequences
- `dvc pull` restores the exact data on any machine with access (verified 13 Dec).
- OAuth app in "Testing" mode: token expires after ~7 days; re-login with `dvc push/pull`.
- CI (Session 09) will need the credentials via a GitHub secret (`GDRIVE_CREDENTIALS_DATA`).
