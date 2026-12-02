# Third-party notices

AlphaSnooker is an independent research project. It is **not affiliated with,
endorsed by, or connected to DeepMind, AlphaGo, AlphaZero, or any professional
snooker organization**.

The project depends on and/or adapts the following third-party components. The
licenses below apply to those components and are not replaced by the project's
PolyForm Noncommercial license.

| Component | License | Usage |
|---|---|---|
| [pooltool / ekiefl](https://github.com/ekiefl/pooltool) (`pooltool-billiards` 0.6.0) | Apache-2.0 | Physics simulation dependency; `src/snooker_ai/collision_compat.py` is adapted from its collision code |
| Panda3D | Modified BSD | Required by pooltool, including for headless simulation |
| PyTorch | BSD-3-Clause | Training/inference dependency |
| NumPy | BSD-3-Clause | Numerical dependency |
| SciPy | BSD-3-Clause | Numerical dependency |
| Numba / llvmlite | BSD-2-Clause / BSD-2-Clause | JIT dependencies |
| Three.js r180 and OrbitControls | MIT | Web rendering assets |

The full Apache-2.0 text for pooltool is in `LICENSES/POOLTOOL-APACHE-2.0.txt`.
The Three.js license text is in `LICENSES/THREE-LICENSE.txt` and is also kept
next to the vendored web assets.

If you redistribute this project, retain these notices and the third-party
license files. The PolyForm Noncommercial terms apply only to original
AlphaSnooker code and to the extent permitted by the third-party licenses.
