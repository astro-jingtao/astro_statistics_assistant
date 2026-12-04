import numpy as np
import pytest

from asa.control import control_1d, match_N_1d, match_N_nd, match_P_1d

np.random.seed(0)


class TestControlMore:
    def test_auto_method_x_A_and_x_B(self):
        # both sides must have enough points in each bin for match_N
        x_A = np.array([1, 1, 2, 2, 2, 3])
        x_B = np.array([1, 1, 2, 2, 3, 3])

        _A_index, _B_index, dist_target, _edges = control_1d(
            x_A, x_B, mode="match_N", auto_method="x_A", bins=2
        )
        assert np.array_equal(np.histogram(x_A, bins=2, range=(1, 3))[0], dist_target)

        _A_index, _B_index, dist_target, _edges = control_1d(
            x_A, x_B, mode="match_N", auto_method="x_B", bins=2
        )
        assert np.array_equal(np.histogram(x_B, bins=2, range=(1, 3))[0], dist_target)

    def test_bad_auto_method(self):
        with pytest.raises(ValueError, match="auto_method must be"):
            control_1d(np.arange(6), np.arange(6), auto_method="union")

    def test_dist_and_edges_must_come_together(self):
        with pytest.raises(ValueError, match="both None or not None"):
            control_1d(np.arange(6), np.arange(6), dist_target=[1, 1])

    def test_bad_mode(self):
        with pytest.raises(ValueError, match="mode must be"):
            control_1d(
                np.arange(6), np.arange(6), mode="match_Q", dist_target=[1, 1], edges=[0, 1, 2]
            )

    def test_match_P_empty_bin_in_parent(self):
        # P_target is nonzero in a bin where x_parent has no data
        with pytest.raises(ValueError, match="no data in non-zero bins"):
            match_P_1d(np.array([1.0, 1.0, 1.0, 1.0]), [0.5, 0.5], [0.5, 1.0, 2.0])

    def test_match_P_no_match_found(self):
        np.random.seed(0)
        x = np.concatenate([np.full(10, 0.75), np.full(2, 1.5)])
        with pytest.raises(ValueError, match="No match found"):
            match_P_1d(x, [0.3, 0.7], [0.5, 1.0, 2.0])

    def test_match_N_non_integer_target(self):
        with pytest.raises(ValueError, match="only integers"):
            match_N_1d(np.arange(10.0), [1.5, 2], [0.0, 5.0, 10.0])

    def test_match_N_insufficient_data(self):
        x = np.array([1.0, 1.0, 7.0])
        with pytest.raises(ValueError, match="less data"):
            match_N_1d(x, [3, 0], [0.0, 5.0, 10.0])

    def test_match_N_nd_non_integer_target(self):
        x = np.arange(8.0).reshape(4, 2)
        with pytest.raises(ValueError, match="only integers"):
            match_N_nd(x, [[1.5, 1]], [[0, 8], [0, 8]])


class Test1D:
    def test_control_1d_explicit(self):
        x_A = np.array([1, 1, 2, 2, 2, 3])
        x_B = np.array([1, 2, 2, 2, 3, 3])
        dist_target = [1, 1]
        edges = [1, 1.5, 3]

        # test mode='match_P'
        A_index, B_index, _dist_target, _edges = control_1d(
            x_A, x_B, mode="match_P", dist_target=dist_target, edges=edges
        )
        assert np.array_equal(dist_target, _dist_target)
        assert np.array_equal(edges, _edges)
        assert np.array_equal(np.histogram(x_A[A_index], bins=edges)[0], [2, 2])
        assert np.array_equal(np.histogram(x_B[B_index], bins=edges)[0], [1, 1])

        # test mode='match_N'
        A_index, B_index, _dist_target, _edges = control_1d(
            x_A, x_B, mode="match_N", dist_target=dist_target, edges=edges
        )
        assert np.array_equal(dist_target, _dist_target)
        assert np.array_equal(edges, _edges)
        assert np.array_equal(np.histogram(x_A[A_index], bins=edges)[0], [1, 1])
        assert np.array_equal(np.histogram(x_B[B_index], bins=edges)[0], [1, 1])

    def test_control_1d_auto(self):

        x_A = np.array([1, 1, 2, 2, 2, 3])
        x_B = np.array([1, 2, 2, 2, 3, 3])

        A_index, B_index, _dist_target, edges = control_1d(x_A, x_B, mode="match_N", bins=2)

        assert np.array_equal(np.histogram(x_A[A_index], bins=edges)[0], [1, 4])
        assert np.array_equal(np.histogram(x_B[B_index], bins=edges)[0], [1, 4])

    def test_match_P_1d(self):
        x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        P_target = [1, 1, 1]
        edges = [0, 3, 6, 10]

        index = match_P_1d(x, P_target, edges)
        assert np.array_equal(np.histogram(x[index], bins=edges)[0], [3, 3, 3])

        x = np.random.randn(100)
        P_target = np.array([1, 2, 1])
        edges = [-3, -1, 1, 3]

        index = match_P_1d(x, P_target, edges)
        P_control = np.histogram(x[index], bins=edges)[0]
        assert np.allclose(P_control / P_control.sum(), P_target / P_target.sum())

        x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        P_target = [1, 1, 1]
        edges = [0, 3, 6, 10]

        index = match_P_1d(x, P_target, edges)
        assert np.array_equal(np.histogram(x[index], bins=edges)[0], [3, 3, 3])

        x = np.array([2] * 10 + [5] * 10 + [8] * 10)
        P_target = [1, 3, 1]
        edges = [0, 3, 6, 10]

        index = match_P_1d(x, P_target, edges)
        assert np.array_equal(np.histogram(x[index], bins=edges)[0], [3, 9, 3])

    def test_match_N_1d(self):

        x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        N_target = [2, 1, 2]
        edges = [0, 3, 6, 10]

        index = match_N_1d(x, N_target, edges)
        # print(x[index])
        assert np.array_equal(np.histogram(x[index], bins=edges)[0], N_target)

        N_target = [10, 1, 2]
        edges = [0, 3, 6, 10]

        with pytest.raises(
            ValueError,
            match=r"^x_parent have less data \(3\) in the bin \[0, 3\) "
            r"than N_target requires \(10\)$",
        ):
            match_N_1d(x, N_target, edges)

        x = np.random.randn(100)
        N_target = [5, 10, 5]
        edges = [-3, -1, 1, 3]

        index = match_N_1d(x, N_target, edges)
        assert np.array_equal(np.histogram(x[index], bins=edges)[0], N_target)


class TestControlSeeding:
    def test_match_N_1d_random_state_reproducible(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=100)
        n_target = [10, 20, 30, 10]
        edges = [-2, -1, 0, 1, 2]
        i1 = match_N_1d(x, n_target, edges, random_state=0)
        i2 = match_N_1d(x, n_target, edges, random_state=0)
        np.testing.assert_array_equal(i1, i2)

    def test_control_1d_forwards_random_state(self):
        rng = np.random.default_rng(4)
        x_A = rng.normal(size=120)
        x_B = rng.normal(0.5, 1.2, size=150)
        kwargs = {"mode": "match_N", "auto_method": "intersection", "bins": 5, "random_state": 2}
        r1 = control_1d(x_A, x_B, **kwargs)
        r2 = control_1d(x_A, x_B, **kwargs)
        np.testing.assert_array_equal(r1[0], r2[0])
        np.testing.assert_array_equal(r1[1], r2[1])


class TestMatchNnd:
    @staticmethod
    def _sample(n: int = 2000) -> np.ndarray:
        return np.random.default_rng(0).uniform(0, 10, size=(n, 2))

    def test_per_cell_counts(self):
        x = self._sample()
        edges = [np.linspace(0, 10, 4), np.linspace(0, 10, 3)]
        N_target = np.array([[10, 20], [0, 30], [40, 5]])
        index = match_N_nd(x, N_target, edges, random_state=0)
        assert len(index) == N_target.sum()
        assert len(np.unique(index)) == len(index)
        H, _ = np.histogramdd(x[index], bins=edges)
        assert np.array_equal(H, N_target)

    def test_3d(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(4000, 3))
        edges = [np.linspace(-2, 2, 3)] * 3
        N_target = np.full((2, 2, 2), 20)
        index = match_N_nd(x, N_target, edges, random_state=0)
        H, _ = np.histogramdd(x[index], bins=edges)
        assert np.array_equal(H, N_target)

    def test_reproducible_and_global_stream_untouched(self):
        x = self._sample()
        edges = [np.linspace(0, 10, 4), np.linspace(0, 10, 3)]
        N_target = np.array([[10, 20], [5, 30], [40, 5]])
        i1 = match_N_nd(x, N_target, edges, random_state=1)
        i2 = match_N_nd(x, N_target, edges, random_state=np.random.default_rng(1))
        np.testing.assert_array_equal(i1, i2)

        state = np.random.get_state()
        np.random.seed(5)
        before = np.random.get_state()[1].copy()
        match_N_nd(x, N_target, edges, random_state=0)
        np.testing.assert_array_equal(before, np.random.get_state()[1])
        np.random.set_state(state)

    def test_right_edge_included_and_outside_ignored(self):
        x = np.array([[0.0, 0.0], [0.5, 1.5], [1.5, 0.5], [2.0, 2.0], [5.0, 5.0], [np.nan, 0.0]])
        edges = [np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])]
        N_target = np.array([[1, 1], [1, 1]])
        index = match_N_nd(x, N_target, edges, random_state=0)
        # (2, 2) reaches the cell [1, 2] x [1, 2] only through the right edge
        assert set(index) == {0, 1, 2, 3}
        H, _ = np.histogramdd(x[index], bins=edges)
        assert np.array_equal(H, N_target)

    def test_insufficient_data(self):
        x = np.array([[0.5, 0.5], [0.2, 0.2], [1.5, 0.5], [0.5, 1.5]])
        edges = [np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])]
        with pytest.raises(
            ValueError, match=r"less data \(0\) in the cell \(1, 1\) than N_target requires \(2\)"
        ):
            match_N_nd(x, [[2, 1], [1, 2]], edges)

    def test_input_validation(self):
        x = np.arange(8.0).reshape(4, 2)
        with pytest.raises(ValueError, match="2D array"):
            match_N_nd(np.arange(8.0), [[1]], [[0, 8]])
        with pytest.raises(ValueError, match="do not match"):
            match_N_nd(x, [1, 1, 1, 1], [[0, 8], [0, 8]])
        with pytest.raises(ValueError, match="do not match"):
            match_N_nd(x, [[1]], [[0, 8]])
        with pytest.raises(ValueError, match=r"edges\[1\] should be a 1D array with"):
            match_N_nd(x, [[1]], [[0, 8], [0, 4, 8]])
        with pytest.raises(ValueError, match=r"edges\[0\] should be increasing"):
            match_N_nd(x, [[1]], [[8, 0], [0, 8]])
