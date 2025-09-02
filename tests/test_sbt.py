"""Testing the spherical bessel transform functions."""

from pathlib import Path

import numpy as np
import pytest

from upf_tools import UPFDict
from upf_tools.sbt import isbt, isbt_vloc, sbt, sbt_vloc

RMIN = 0
RMAX = 10
sssp = Path(__file__).parent / "sssp"

upffiles = [f for ext in ["upf", "UPF"] for f in sssp.glob(f"*.{ext}")]


@pytest.mark.parametrize("filename", upffiles)
def test_sbt_isbt_rhoatom(filename):
    psp = UPFDict.from_upf(filename)
    # qmax > 20 leads to poor agreement for some pseudos
    q = np.linspace(0, 20, 200)
    ridx = np.where((psp["mesh"]["r"] >= RMIN) & (psp["mesh"]["r"] <= RMAX))[0]
    r = psp["mesh"]["r"][ridx]
    f = psp["rhoatom"][ridx]
    fq = sbt(r, f, q, l=0, has_r2=True, has_4pi=True)
    fr = 4 * np.pi * r**2 * isbt(q, fq, r, l=0)
    assert np.allclose(fr, f, atol=1e-2), max(np.abs(fr - f))


# @pytest.mark.parametrize("filename", upffiles)
# def test_sbt_isbt_nlcc(filename):
#     psp = UPFDict.from_upf(filename)
#     if 'nlcc' not in psp:
#         return
#     q = np.linspace(0, 20, 200)
#     # sssp/ni_pbe_v1.4.uspp.F.UPF has nlcc=0 at r=0; set RMIN>0 to avoid problems
#     ridx = np.where((psp['mesh']['r'] > RMIN) & (psp['mesh']['r'] <= RMAX))[0]
#     r = psp['mesh']['r'][ridx]
#     f = psp['nlcc'][ridx]
#     fq = sbt(r, f, q, l=0, has_r2=False, has_4pi=False)
#     fr = isbt(q, fq, r, l=0)
#     assert np.allclose(fr, f, atol=1e-1), max(np.abs(fr - f))


# @pytest.mark.parametrize("filename", upffiles)
# def test_sbt_isbt_beta(filename):
#     psp = UPFDict.from_upf(filename)
#     q = np.linspace(0, 200, 2000)
#     r = psp['mesh']['r']
#     for beta in psp['nonlocal']['beta']:
#         f = beta['content'] / 2  # Ry -> Ha
#         if 'cutoff_radius_index' in beta:
#             ridx = beta['cutoff_radius_index']
#             r = r[:ridx]
#             f = f[:ridx]
#         elif 'cutoff_radius' in beta:
#             ridx = np.argmin(np.abs(r - beta['cutoff_radius'])) + 1
#             if ridx == 0:
#                 ridx = min(len(r), len(f))
#             r = r[:ridx]
#             f = f[:ridx]
#         else:
#             ridx = min(len(r), len(f))
#             r = r[:ridx]
#             f = f[:ridx]
#         fq = sbt(r, f, q, l=beta['angular_momentum'], has_r2=True, has_4pi=False)
#         fr = r**2 * isbt(q, fq, r, l=beta['angular_momentum'])
#         assert np.allclose(fr, f, atol=1e-1), max(np.abs(fr - f))


# @pytest.mark.parametrize("filename", upffiles)
# def test_sbt_isbt_chi(filename):
#     psp = UPFDict.from_upf(filename)
#     q = np.linspace(0, 200, 2000)
#     for chi in psp['pswfc']['chi']:
#         fq = sbt(psp['mesh']['r'], chi['content'], q, l=int(chi['l']), has_r2=True, has_4pi=False)
#         fr = psp['mesh']['r']**2 * isbt(q, fq, psp['mesh']['r'], l=int(chi['l']))
#         assert np.allclose(fr, chi['content'], atol=1e-1), max(np.abs(fr - chi['content']))


# @pytest.mark.parametrize("filename", upffiles)
# def test_sbt_isbt_vloc(filename):
#     psp = UPFDict.from_upf(filename)
#     q = np.linspace(0.001, 30, 300)
#     # Exclude r=0 to avoid singularity in Coulomb and erf corrections
#     ridx = np.where((psp['mesh']['r'] > RMIN) & (psp['mesh']['r'] <= RMAX))[0]
#     r = psp['mesh']['r'][ridx]
#     f = psp['local'][ridx] / 2 # Ry -> Ha
#     fq = sbt_vloc(r, f, q, z=psp['header']['z_valence'])
#     fr = isbt_vloc(q, fq, r, z=psp['header']['z_valence'])
#     assert np.allclose(fr, f, atol=1e-1), max(np.abs(fr - f))
