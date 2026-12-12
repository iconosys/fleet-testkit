# Security policy

## Supported versions

fleet-testkit is in its 0.x series. Only the latest released version gets security
fixes; a fix ships as a new patch release.

| Version | Supported |
|---------|-----------|
| latest 0.x release | yes |
| older releases | no |

## Reporting a vulnerability

Please report a vulnerability privately, never in a public issue or pull request.

Use GitHub's private vulnerability reporting on this repository: open the
repository's **Security** tab and choose **Report a vulnerability**. The report
reaches the maintainer only.

Include what you can of the following:

- the fleet-testkit version and how you installed it;
- your operating system, Python version and pytest version;
- what an attacker can do, and the steps or input that show it.

You should get a first reply within seven days. Once a fix is released, the
advisory is published with credit to you unless you ask otherwise.

## Scope

fleet-testkit runs inside your own test runs and signals only process groups its
supervisor created. Reports in scope include a signal reaching a process the
supervisor did not create, a supervisor socket another local user can connect to,
and a ledger or failure report exposing a secret value. Problems in pytest or
pytest-xdist themselves belong with those projects.
