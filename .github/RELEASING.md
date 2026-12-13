# Releasing Uru

Create a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
on PyPI with these settings.

| Field | Value |
|---|---|
| PyPI project name | `uru-compose` |
| Owner | `felipecruz` |
| Repository | `uru` |
| Workflow filename | `package.yml` |
| Environment | `pypi` |

Once the workflow and release commit are on GitHub, push a tag matching the
package version. For version 0.0.1, use `git tag v0.0.1` and
`git push origin v0.0.1`. The workflow runs tests, builds and checks both
distributions, and publishes them using the Trusted Publisher.
