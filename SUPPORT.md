# Getting help with freshdata

**Docs:** the [README](https://github.com/FreshCode-Org/freshdata#readme) and the
[API reference](https://freshcode-org.github.io/freshdata/api-reference/). The README section
"Known differences between pandas and Polars" answers most "is this supposed to happen?" questions.

**Questions and ideas:** use
[GitHub Discussions](https://github.com/FreshCode-Org/freshdata/discussions).
Issues are for reproducible bugs, dirty datasets and concrete feature requests.

**Bugs:** open an issue with the bug template. Include a minimal DataFrame and the
`fd.suggest_plan(df).to_dict()` output you got, and what you expected.

**Security and privacy reports:** do not open a public issue. Use
[private vulnerability reporting](https://github.com/FreshCode-Org/freshdata/security/advisories/new)
(see SECURITY.md).

**Contributing:** start with [CONTRIBUTING.md](CONTRIBUTING.md) and the
[architecture map](ARCHITECTURE.md).

**Support expectations:** freshdata is maintained on a best-effort basis.
Reports with a failing snippet get priority.
