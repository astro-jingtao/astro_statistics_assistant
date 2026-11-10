import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from asa.projection_methods import get_LDA_projection, lda_loop


def make_two_class_data(n=100, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=(n, 3)) - np.array([2, 0, 0])
    x1 = rng.normal(size=(n, 3)) + np.array([2, 0, 0])
    x = np.vstack([x0, x1])
    y = np.array([0] * n + [1] * n)
    return x, y


def make_three_class_data(n=60, seed=1):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0]])
    xs = [rng.normal(size=(n, 3)) + c for c in centers]
    x = np.vstack(xs)
    y = np.repeat([0, 1, 2], n)
    return x, y


class TestGetLDAProjection:

    def test_projection_separates_classes(self):
        x, y = make_two_class_data()
        proj = get_LDA_projection(x, y, n_components=1)
        assert proj.shape == (2 * 100, 1)
        assert proj[y == 0].mean() < proj[y == 1].mean()

    def test_return_more_gives_lda(self):
        x, y = make_two_class_data()
        proj, lda = get_LDA_projection(x, y, return_more=True)
        assert proj.shape == (2 * 100, 1)
        assert isinstance(lda, LinearDiscriminantAnalysis)
        assert lda.scalings_.shape == (3, 1)

    def test_two_components_three_classes(self):
        x, y = make_three_class_data()
        proj = get_LDA_projection(x, y, n_components=2)
        assert proj.shape == (3 * 60, 2)

    def test_use_transform_false_separates_classes(self):
        x, y = make_two_class_data()
        proj_raw = get_LDA_projection(x, y, use_transform=False)
        assert proj_raw.shape == (2 * 100, 1)
        # Uncentered projection still orders the two classes.
        assert proj_raw[y == 0].mean() < proj_raw[y == 1].mean()

    def test_lda_kwargs_passed_through(self):
        x, y = make_two_class_data()
        proj, _lda = get_LDA_projection(x, y, return_more=True,
                                       LDA_kwargs={'solver': 'eigen'})
        assert proj.shape == (2 * 100, 1)


class TestLdaLoop:

    def test_shapes_and_orthonormal_directions(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(200, 4))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
        proj, null = lda_loop(X, y, n_loop=2)

        assert proj.shape == (4, 2)
        assert null.shape == (4, 2)

        # Each direction is a unit vector.
        assert np.allclose(np.linalg.norm(proj, axis=0), 1)
        # Directions found in successive iterations are orthogonal.
        assert np.isclose(proj[:, 0] @ proj[:, 1], 0, atol=1e-10)
        # The null space is the orthogonal complement of the found directions.
        assert np.allclose(proj.T @ null, 0, atol=1e-8)

    def test_first_direction_matches_direct_lda(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(200, 3))
        y = (X[:, 0] > 0).astype(int)
        proj, _ = lda_loop(X, y, n_loop=1)

        lda = LinearDiscriminantAnalysis(n_components=1, solver='eigen')
        lda.fit(X, y)
        direct = lda.scalings_[:, 0]
        direct = direct / np.linalg.norm(direct)
        assert np.isclose(abs(proj[:, 0] @ direct), 1, atol=1e-8)
