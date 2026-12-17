# Releasing exactcover

## Release verification

A release candidate must pass, on the exact revision being tagged:

1. **Differential oracle** (`.github/workflows/oracle.yml`, job `exactextract`).
   Reference fixtures are regenerated from the pinned `exactextract` version and
   must match the committed copy in `tests/fixtures`; coverage and geographic
   reductions are then compared against exactextract. Locally:

   ```sh
   cargo test --test exactextract_differential
   ```

2. **Release check** (job `release-check`, run on `v*` tags or manual dispatch).
   It requires the oracle job to have succeeded, then runs
   `cargo publish --dry-run` to verify the registry package without publishing.

3. **Local gates**:

   ```sh
   cargo fmt --check
   cargo test
   cargo test --doc
   cargo clippy --all-targets -- -D warnings
   ```

## Dependencies

`pure-proj-core` 0.2 provides affine transforms and geodesic calculations.
Only tests use `pure-proj` 0.2 for CRS transformations. Both come from crates.io.
No path or git dependencies may remain in `Cargo.toml` when publishing.
