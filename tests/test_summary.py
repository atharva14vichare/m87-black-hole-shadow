"""Conventions of the final numbers: a wrong sign here would reverse a conclusion."""
import numpy as np
import pytest

from umbra.cli import NULLS, RINGS
from umbra.paper import num, pm
from umbra.summary import bayes_factor, circ, margin, theta_g


def test_positive_margin_favours_the_ring():
    bic = {"ring1+1": -100.0, "ring3+3": -150.0, "gauss+1": 50.0, "gauss+5": -140.0}
    m = margin(bic)
    assert (m["dbic"], m["ring"], m["null"]) == (10.0, "ring3+3", "gauss+5")
    assert margin(bic, kmax=13)["dbic"] == 150.0          # only ring1+1 (9) and gauss+1 (8 parameters)


def test_wider_prior_ranges_penalise_every_additional_gaussian():
    logz = {"ring1+1": -10.0, "gauss+3": -8.0}
    base = bayes_factor(logz)
    assert base == pytest.approx(-2.0 - np.log(len(RINGS)) + np.log(len(NULLS)))
    assert bayes_factor(logz, width=2) - base == pytest.approx(2 * 4 * np.log(2))      # two more Gaussians, four ranges each


def test_mass_and_angular_size_agree_with_the_literature():
    """6.5e9 Msun at 16.8 Mpc is 3.8 uas (EHT Paper VI)."""
    assert theta_g(6.5, 16.8) == pytest.approx(3.8, abs=0.03)


def test_circular_mean_across_north():
    mean, std = circ(np.radians([350, 10, 5, 355]))
    assert min(mean, 360 - mean) < 1e-6 and 7 < std < 9


def test_number_formatting():
    assert num(-3.6) == "$-$4" and num(-0.2) == "0" and num(4.25, 1) == "4.2"
    assert pm([0, 1.0, 2.0, 3.5, 9]) == "2.0^{+1.5}_{-1.0}"
