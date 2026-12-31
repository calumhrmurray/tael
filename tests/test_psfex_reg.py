"""The focal plane's bases."""

import numpy as np

from tael.psfex_reg import (
    local_to_global,
    psfex_to_ortho_matrix,
)


def test_psfex_to_ortho_round_trip():
    rng = np.random.default_rng(7)
    M = psfex_to_ortho_matrix(1053.7, 1969.9, 2339.8, 4413.7)
    B = rng.normal(size=(6, 15, 15))
    L = np.tensordot(M, B, axes=(1, 0))
    B_rec = np.tensordot(np.linalg.inv(M), L, axes=(1, 0))
    np.testing.assert_allclose(B_rec, B, atol=1e-13)


def test_top_bottom_ccd_rotation_is_self_inverse():
    rng = np.random.default_rng(11)
    L = rng.normal(size=(6, 11, 11))
    for ccd in (0, 12, 17, 18, 25, 36, 39):
        Lg = local_to_global(L, ccd)
        L_back = local_to_global(Lg, ccd)
        np.testing.assert_allclose(L_back, L, atol=1e-15)
