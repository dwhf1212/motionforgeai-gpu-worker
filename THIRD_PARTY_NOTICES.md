# Third-party notices and evidence

This file identifies the evidence that must accompany MotionForge distributions.
It is not itself a replacement for the license text required by a dependency.

## Python artifacts audited on 2026-07-21

The exact installed Python runtime packages and package-published license metadata
are recorded in these CycloneDX 1.6 SBOMs:

- `qa/supply_chain/control-plane.cyclonedx.json`
- `qa/supply_chain/gpu-agent.cyclonedx.json`
- `qa/supply_chain/model-packager.cyclonedx.json`

The corresponding exact requirements snapshots and OSV results are stored beside
the SBOMs. `qa/supply_chain/audit-summary.json` records the environment, pinned
audit tools, wheel hashes, component counts, and overall result. All third-party
components in the three current runtime SBOMs have license metadata; the
MotionForge root components remain governed by the project owner's distribution
terms and are not licensed by this notice.

The current audit covers only the three Python artifacts built from this source:

- `motionforge-control-plane`
- `motionforge-gpu-agent`
- `motionforge-model-packager`

Run `python scripts/audit_python_supply_chain.py` before producing a new Python
distribution. A previous `PASSED` report is historical evidence, not a substitute
for auditing newly resolved versions.

The macOS Internal-QA packager copies this notice, the three SBOMs, exact
requirements, per-package OSV responses, and `audit-summary.json` into both the
ZIP and DMG delivery payload. `SUPPLY_CHAIN_SHA256SUMS.txt` binds those copied
files to the delivery set.

## Non-Python distribution obligations

Before shipping a package that actually contains any of the following, include
the exact license files and notices for the versions bundled in that package:

- Qt Community Edition and its LGPL deployment materials;
- OpenSSL or other TLS libraries when bundled rather than provided by the OS;
- ComfyUI and every custom node used by the registered workflow;
- Wan2.2 base models and related model notices;
- FFmpeg when included by SpriteForge or another component.

The Internal-QA macOS packaging process must inventory the binaries actually
copied into the `.app`; a source-level checklist cannot establish those contents.

## Rights not granted

This source package does not grant rights to LoRA training data, game characters,
artwork, effect assets, third-party model weights, or any other separately
licensed content.
