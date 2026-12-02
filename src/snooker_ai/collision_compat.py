"""Numerical contact-position fix for the pinned pooltool 0.6.0 resolver.

Keep its friction/restitution and continual-contact resolution. Only replace the
quadratic root filter which evaluates 0/0 for a real zero root, and guard the
empty/degenerate root case with the upstream symmetric positioning fallback.
Imported lazily after import_pooltool(), never patches installed site-packages.
"""

import numpy as np
from pooltool import constants, ptmath
from pooltool.physics.resolve.ball_ball.frictional_inelastic import FrictionalInelastic


class StableFrictionalInelastic(FrictionalInelastic):
    def make_kiss(self, ball1, ball2):
        r1, r2 = ball1.state.rvw[0], ball2.state.rvw[0]
        v1, v2 = ball1.state.rvw[1], ball2.state.rvw[1]
        delta, velocity = r2 - r1, v2 - v1
        distance = float(np.linalg.norm(delta))
        if not np.isfinite(distance) or distance < 1e-12:
            raise ValueError("Cannot resolve coincident/non-finite ball centres")
        spacer = constants.MIN_DIST
        fallback = True
        if not (
            ball1.state.s in constants.nontranslating and ball2.state.s in constants.nontranslating
        ):
            roots = ptmath.roots.quadratic.solve_complex(
                float(velocity @ velocity),
                float(2 * velocity @ delta),
                float(delta @ delta - (2 * ball1.params.R + spacer) ** 2),
            )
            # Equivalent to the old relative test for nonzero real roots, with
            # exact real zero roots accepted and NaNs excluded explicitly.
            valid = np.isfinite(roots) & (
                (np.abs(roots.imag) < 1e-3 * np.abs(roots.real)) | (roots.imag == 0)
            )
            real_roots = roots[valid].real
            if len(real_roots):
                t = real_roots[np.abs(real_roots).argmin()]
                a, b = r1 + t * v1, r2 + t * v2
                fallback = not (
                    np.isfinite(a).all()
                    and np.isfinite(b).all()
                    and np.linalg.norm((a + b - r1 - r2) / 2) <= 5 * spacer
                )
        if fallback:
            a, b = self._apply_fallback_positioning(ball1, ball2, r1, r2, spacer)
        ball1.state.rvw[0], ball2.state.rvw[0] = a, b
        return ball1, ball2
