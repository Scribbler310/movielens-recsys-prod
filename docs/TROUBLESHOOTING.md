# Troubleshooting

Problems hit while building this project, and the fix for each.

### T1. `uv lock`: "there is no version of triton==3.9.0+...rocm10.2.0"

- **Cause:** AMD publishes `triton` only for Linux. uv reads torch's requirements from one wheel's metadata and assumes every platform shares them. AMD's Linux torch wheel requires triton, while the Windows wheel does not.
- **Fix:** add `override-dependencies = ["triton ; sys_platform == 'linux'"]` under `[tool.uv]`. CPU torch on Linux doesn't need triton either, so this changes nothing there.

### T2. `uv lock`: "there is no version of amd-torch-device-gfx12-0"

- **Cause:** `[tool.uv.sources]` applies only to direct dependencies. Transitive packages can't be fetched from an `explicit` index.
- **Fix:** list each AMD runtime package as a direct dependency with a `sys_platform == 'win32'` marker. They are `amd-torch-device-gfx1201`, `amd-torch-device-gfx12-0`, `rocm`, `rocm-bootstrap`, `rocm-sdk-core`, `rocm-sdk-libraries` and `rocm-sdk-device-gfx1201`.

### T3. `uv sync`: "The wheel is invalid: Invalid entry point name in [console_scripts]: amdclang++"

- **Cause:** AMD's `rocm-sdk-core` wheel declares a command named `amdclang++`. `+` isn't allowed in entry-point names under the Python packaging spec, and uv enforces that strictly. pip is lenient. Without this package, `import torch` fails with `UnboundLocalError: ... 'py_module'`.
- **Fix:** `uv sync --frozen --inexact --no-install-package rocm-sdk-core`, then `pip install --no-deps --index-url https://stable.repo.amd.com/rocm/whl-next/ rocm-sdk-core==10.2.0`. `--inexact` stops later syncs from removing it. `scripts/setup-venv.sh` does both steps.

### T4. Spark image was 6 GB

- **Cause:** uv's download cache stayed inside the image layer (the venv itself is 754 MB).
- **Fix:** `UV_NO_CACHE=1` in the Dockerfile. The image dropped to 1.86 GB.

### T5. PySpark warning: "does not yet fully support pandas >= 3.0.0"

- **Fix:** pin pandas 2.3.3 everywhere (DECISIONS D0.4).

### T6. Download fails: "schannel: SEC_E_UNTRUSTED_ROOT" from files.grouplens.org

- **Cause:** the server's chain is valid (`openssl s_client` reports `Verify return code: 0`) but ends at emSign Root CA - G1. That root is in Mozilla's CA bundle and not in this machine's Windows certificate store, which Git Bash's curl uses.
- **Fix:** download with Python using `certifi` (Mozilla's bundle) and full verification, then check GroupLens' published MD5 (`scripts/download_data.py`). Certificate checks are never turned off.

### T7. `src/data/` was missing from git

- **Cause:** the `.gitignore` rule `data/` matches a folder named `data` at any depth, including `src/data/`.
- **Fix:** anchor it to the repo root with `/data/`.
