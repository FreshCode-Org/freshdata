# Getting help with FreshData

**Docs first:** https://freshcode-org.github.io/freshdata/ — the FAQ,
[honest limitations](https://freshcode-org.github.io/freshdata/limitations/),
and [trust claims](https://freshcode-org.github.io/freshdata/trust-claims/)
pages answer most "is this supposed to happen?" questions.

**Questions & ideas:** use
[GitHub Discussions](https://github.com/FreshCode-Org/freshdata/discussions).
Issues are for reproducible bugs and concrete feature requests (there are
templates for both).

**Bugs:** open an issue with the bug template. The single most useful thing
you can include is a minimal DataFrame + the `fd.suggest_plan(df).to_dict()`
output you got vs expected.

**Security / privacy reports:** do NOT open a public issue. Use
[private vulnerability reporting](https://github.com/FreshCode-Org/freshdata/security/advisories/new)
(see SECURITY.md).

**Want to contribute?** Start with [CONTRIBUTING.md](CONTRIBUTING.md), the
[architecture map](ARCHITECTURE.md), and the
[contributor roadmap](docs/community/contributor-roadmap.md).

**Support expectations:** FreshData is maintained on a best-effort basis.
Reproducible bug reports with a failing snippet get priority; "it doesn't
work" reports without data shape/dtypes usually need a round-trip first.
