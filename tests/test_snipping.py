import cooler
import bioframe
import os.path as op

import cooltools.api
import numpy as np
import pandas as pd
import pytest

from click.testing import CliRunner
from cooltools.cli import cli


def test_pileup_cli_npz(request, tmpdir):
    in_cool = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    in_features = op.join(request.fspath.dirname, "data/CN.mm9.toy_features.bed")
    in_regions = op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed")
    in_expected = op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv")
    out_file = op.join(tmpdir, "tmp.npz")
    runner = CliRunner()
    # Output npz file:
    result = runner.invoke(
        cli,
        [
            "pileup",
            in_cool,
            in_features,
            "--view",
            in_regions,
            "--expected",
            in_expected,
            "--flank",
            300000,
            "--ignore-diags",
            2,
            "--clr-weight-name",
            "weight",
            "--features-format",
            "bed",
            "--nproc",
            1,
            "--store-snips",
            "--out",
            out_file,
        ],
    )
    assert result.exit_code == 0


def test_pileup_cli_hdf5(request, tmpdir):
    in_cool = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    in_features = op.join(request.fspath.dirname, "data/CN.mm9.toy_features.bed")
    in_regions = op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed")
    in_expected = op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv")
    out_file = op.join(tmpdir, "tmp.hdf5")
    runner = CliRunner()

    # Output hdf5 file:
    result = runner.invoke(
        cli,
        [
            "pileup",
            in_cool,
            in_features,
            "--view",
            in_regions,
            "--expected",
            in_expected,
            "--flank",
            300000,
            "--ignore-diags",
            2,
            "--clr-weight-name",
            "weight",
            "--features-format",
            "bed",
            "--nproc",
            1,
            "--store-snips",
            "--out",
            out_file,
            "--out-format",
            "HDF5",
        ],
    )
    assert result.exit_code == 0


def test_pileup(request):
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    exp = pd.read_table(op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )

    # I.
    # Example on-diagonal features, two regions from annotated genomic regions:
    windows = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": [83000000, 108_000_000],
            "end": [88_000_000, 113_000_000],
        }
    )

    stack = cooltools.api.snipping.pileup(clr, windows, view_df=None, flank=None)
    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)
    # Check that NaNs were propagated
    assert np.all(np.isnan(stack[0, 2, :]))
    assert not np.all(np.isnan(stack))
    # check multiprocessed result
    stack_pooled = cooltools.api.snipping.pileup(clr, windows, view_df=None, flank=None, nproc=3)
    assert np.array_equal(stack, stack_pooled, equal_nan=True)

    stack = cooltools.api.snipping.pileup(
        clr, windows, view_df=view_df, expected_df=exp, flank=None
    )
    # Check that the size of snips is OK and there are two of them.
    # Now with view and expected:
    assert stack.shape == (2, 5, 5)
    

    # II.
    # Example off-diagonal features, two features from annotated genomic regions:
    windows = pd.DataFrame(
        {
            "chrom1": ["chr1", "chr1"],
            "start1": [102_000_000, 107_000_000],
            "end1": [107_000_000, 112_000_000],
            "chrom2": ["chr1", "chr1"],
            "start2": [107_000_000, 113_000_000],
            "end2": [112_000_000, 118_000_000],
        }
    )
    stack = cooltools.api.snipping.pileup(
        clr, windows, view_df=view_df, expected_df=exp, flank=None
    )
    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)
    # check multiprocessed result
    stack_pooled = cooltools.api.snipping.pileup(
        clr, windows, view_df=view_df, expected_df=exp, flank=None, nproc=3
    )
    assert np.array_equal(stack, stack_pooled, equal_nan=True)

    # III.
    # Example off-diagonal features, one region outside the view:
    windows = pd.DataFrame(
        {
            "chrom1": ["chr1", "chr1"],
            "start1": [90_000_000, 105_000_000],
            "end1": [95_000_000, 110_000_000],
            "chrom2": ["chr1", "chr1"],
            "start2": [105_000_000, 110_000_000],
            "end2": [110_000_000, 115_000_000],
        }
    )
    stack = cooltools.api.snipping.pileup(
        clr, windows, view_df=view_df, expected_df=exp, flank=None
    )
    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)

    assert np.all(np.isnan(stack[0]))

    # IV.
    # Example on-diagonal features, not valid bedframes (start>end):
    windows = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": [107_000_000, 108_000_000],
            "end": [102_000_000, 113_000_000],
        }
    )
    with pytest.raises(ValueError):
        stack = cooltools.api.snipping.pileup(clr, windows, view_df, exp, flank=None)
    with pytest.raises(ValueError):
        stack_pooled = cooltools.api.snipping.pileup(clr, windows, view_df, exp, flank=None, nproc=3)

    # DRAFT # Should work with force=True:
    # stack = cooltools.api.snipping.pileup(clr, windows, view_df, exp, flank=None, force=True)
    # # Check that the size of snips is OK and there are two of them:
    # assert stack.shape == (2, 5, 5,)

    # IV.
    # Example of-diagonal features not valid bedframes (start>end):
    windows = pd.DataFrame(
        {
            "chrom1": ["chr1", "chr1"],
            "start1": [107_000_000, 107_000_000],
            "end1": [102_000_000, 112_000_000],
            "chrom2": ["chr1", "chr1"],
            "start2": [107_000_000, 113_000_000],
            "end2": [112_000_000, 118_000_000],
        }
    )
    with pytest.raises(ValueError):
        stack = cooltools.api.snipping.pileup(
            clr, windows, view_df=view_df, expected_df=exp, flank=None
        )

    # DRAFT # Should work with force=True:
    # stack = cooltools.api.snipping.pileup(clr, windows, view_df, exp, flank=0, force=True)
    # # Check that the size of snips is OK and there are two of them:
    # assert stack.shape == (2, 5, 5,)


def test_ondiag__pileup_with_expected(request):
    """
    Test the snipping on matrix:
    """
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    exp = pd.read_table(op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    for snipper_class in (
        cooltools.api.snipping.ObsExpSnipper,
        cooltools.api.snipping.ExpectedSnipper,
    ):
        snipper = snipper_class(clr, exp, view_df=view_df)

        # I.
        # Example region with windows, two regions from annotated genomic regions:
        windows = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 105_000_000], flank_bp=2_000_000
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )
        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

        # Check that the size of snips is OK and there are two of them:
        assert stack.shape == (2, 5, 5)

        # II.
        # Example region with windows, second window comes from unannotated genomic region:
        windows = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [120_000_000, 160_000_000], flank_bp=2_000_000
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )

        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

        assert stack.shape == (2, 5, 5)
        assert np.all(np.isnan(stack[1]))


def test_ondiag__pileup_without_expected(request):
    """
    Test the snipping on matrix:
    """
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )

    # I.
    # Example region with windows, two regions from annotated genomic regions:
    windows = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [120_000_000, 160_000_000], flank_bp=2_000_000
    )

    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )
    snipper = cooltools.api.snipping.CoolerSnipper(clr, view_df=view_df, min_diag=None)
    stack = cooltools.api.snipping._pileup(
        windows, snipper.select, snipper.snip, map=map
    )

    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)

    # II.
    # Example region with windows, second window comes from unannotated genomic region:
    windows = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [120_000_000, 160_000_000], flank_bp=2_000_000
    )
    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )

    stack = cooltools.api.snipping._pileup(
        windows, snipper.select, snipper.snip, map=map
    )

    assert stack.shape == (2, 5, 5)
    assert np.all(np.isfinite(stack[0]))
    assert np.all(np.isnan(stack[1]))


def test_offdiag__pileup_with_expected(request):
    """
    Test the snipping on matrix:
    """
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    exp = pd.read_table(op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    for snipper_class in (
        cooltools.api.snipping.ObsExpSnipper,
        cooltools.api.snipping.ExpectedSnipper,
    ):
        snipper = snipper_class(clr, exp, view_df=view_df)

        # I.
        # Example region with windows, two off-diagonal features from annotated genomic regions:
        windows1 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 105_000_000], flank_bp=2_000_000
        )
        windows2 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [105_000_000, 109_000_000], flank_bp=2_000_000
        )
        windows = pd.merge(
            windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )

        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

        # Check that the size of snips is OK and there are two of them:
        assert stack.shape == (2, 5, 5)

        # II.
        # Example region with windows, second window is between two different regions:
        windows1 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
        )
        windows2 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [105_000_000, 109_000_000], flank_bp=2_000_000
        )
        windows = pd.merge(
            windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )

        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

        assert stack.shape == (2, 5, 5)
        assert np.all(np.isnan(stack[1]))

        # III.
        # Example region with windows on diagonal, treated as off-diagonal. Check bottom
        # triangle is all NaN
        windows1 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
        )
        windows2 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
        )
        windows = pd.merge(
            windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )

        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

        assert stack.shape == (2, 5, 5)
        assert np.all(
            [np.all(np.isnan(snip[np.tril_indices_from(snip, 1)])) for snip in stack]
        )


def test_offdiag__pileup_without_expected(request):
    """
    Test the snipping on matrix:
    """
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )

    # I.
    # Example region with windows, two regions from annotated genomic regions:
    windows1 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [102_000_000, 105_000_000], flank_bp=2_000_000
    )
    windows2 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [105_000_000, 109_000_000], flank_bp=2_000_000
    )
    windows = pd.merge(
        windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
    )
    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )

    snipper = cooltools.api.snipping.CoolerSnipper(clr, view_df=view_df, min_diag=None)
    stack = cooltools.api.snipping._pileup(
        windows, snipper.select, snipper.snip, map=map
    )

    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)

    # II.
    # Example region with windows, second window comes from unannotated genomic region:
    windows1 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
    )
    windows2 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [105_000_000, 109_000_000], flank_bp=2_000_000
    )
    windows = pd.merge(
        windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
    )
    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )

    stack = cooltools.api.snipping._pileup(
        windows, snipper.select, snipper.snip, map=map
    )

    assert stack.shape == (2, 5, 5)
    assert np.all(np.isfinite(stack[0]))
    assert np.all(np.isnan(stack[1]))

    # III.
    # Example region with windows on diagonal, treated as off-diagonal. Check bottom
    # triangle is all NaN
    snipper = cooltools.api.snipping.CoolerSnipper(clr, view_df=view_df, min_diag=2)
    windows1 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
    )
    windows2 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
    )
    windows = pd.merge(
        windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
    )
    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )

    stack = cooltools.api.snipping._pileup(
        windows, snipper.select, snipper.snip, map=map
    )

    assert stack.shape == (2, 5, 5)
    assert np.all(
        [np.all(np.isnan(snip[np.tril_indices_from(snip, 1)])) for snip in stack]
    )


def test_snipper_with_view_and_expected(request):
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    exp = pd.read_table(op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    for snipper_class in (
        cooltools.api.snipping.ObsExpSnipper,
        cooltools.api.snipping.ExpectedSnipper,
    ):
        snipper = snipper_class(clr, exp, view_df=view_df)
        matrix = snipper.select("foo", "foo")
        snippet = snipper.snip(
            matrix, "foo", "foo", (110_000_000, 120_000_000, 110_000_000, 120_000_000)
        )
        assert snippet.shape is not None


def test_pileup_interleaved_regions():
    features = pd.DataFrame(
        {
            "region": ["chr2", "chr1", "chr2", "chr1"],
            "start": [4, 2, 7, 9],
            "end": [6, 4, 9, 11],
        }
    )

    def select(region1, region2):
        return np.float32 if region1 == "chr2" else np.float64

    def snip(dtype, region1, region2, coords):
        start, end = coords[:2]
        return np.full((end - start, 2), start, dtype=dtype)

    stack = cooltools.api.snipping._pileup(features, select, snip)
    assert stack.dtype == np.float64
    np.testing.assert_array_equal(stack[:, 0, 0], features["start"])

    # A single row in the second group must not broadcast to two rows.
    features.loc[features["region"] == "chr1", "end"] -= 1
    with pytest.raises(ValueError):
        cooltools.api.snipping._pileup(features, select, snip)


def test_pileup_fixed_bins_without_offset_reads(request, monkeypatch):
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    view = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    windows = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": [80_000_000, 110_000_000],
            "end": [85_000_000, 115_000_000],
        }
    )

    def unexpected_offset(region):
        pytest.fail(f"Unexpected offset lookup for {region}")

    monkeypatch.setattr(clr, "offset", unexpected_offset)
    with pytest.warns(UserWarning, match="Some features"):
        stack = cooltools.api.snipping.pileup(clr, windows, view_df=view, flank=None)
    assert stack.shape == (2, 5, 5)
    assert np.isnan(stack[0]).all()
    assert np.isfinite(stack[1]).any()


def test_select_variable_bins(tmp_path):
    path = str(tmp_path / "variable.cool")
    bins = pd.DataFrame(
        {"chrom": ["chr1"] * 4, "start": [0, 10, 30, 45], "end": [10, 30, 45, 60]}
    )
    pixels = pd.DataFrame({"bin1_id": [1], "bin2_id": [3], "count": [7]})
    cooler.create_cooler(path, bins, pixels)
    clr = cooler.Cooler(path)
    assert clr.binsize is None
    view = pd.DataFrame({"chrom": ["chr1"], "start": [11], "end": [60], "name": ["foo"]})
    snipper = cooltools.api.snipping.CoolerSnipper(
        clr, view_df=view, cooler_opts={"balance": False}
    )
    matrix = snipper.select("foo", "foo")
    assert snipper.offsets["foo"] == 1
    assert matrix.shape == (3, 3)
    assert matrix[0, 2] == 7


def test_unbalanced_rectangular_snip(request):
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    view = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    view.loc[1, "start"] = 100_500_000
    view.loc[1, "end"] = 130_000_000
    snipper = cooltools.api.snipping.CoolerSnipper(
        clr, view_df=view, cooler_opts={"balance": False}, min_diag=None
    )
    matrix = snipper.select("foo", "bar")
    assert matrix.shape == (50, 30)
    snippet = snipper.snip(
        matrix, "foo", "bar", (110_000_000, 115_000_000, 126_000_000, 130_000_000)
    )
    np.testing.assert_array_equal(snippet, matrix[10:15, 26:30].toarray())


def test_cooler_snipper_with_view(request):
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    snipper = cooltools.api.snipping.CoolerSnipper(clr, view_df=view_df)
    matrix = snipper.select("foo", "foo")
    snippet = snipper.snip(
        matrix, "foo", "foo", (110_000_000, 120_000_000, 110_000_000, 120_000_000)
    )
    assert snippet.shape is not None
