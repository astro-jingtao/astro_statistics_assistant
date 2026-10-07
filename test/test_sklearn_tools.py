import numpy as np
import pytest
from sklearn.mixture import GaussianMixture as SK_GaussianMixture

from asa.sklearn_tools.mixture import GaussianMixture


class TestGaussianMixtureMore:

    def make_fitted(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(size=(100, 2)),
                       rng.normal(size=(100, 2)) + 5])
        gmm = GaussianMixture(n_components=2, random_state=0)
        gmm.fit(X)
        return X, gmm

    def test_fix_weights_requires_init(self):
        with pytest.raises(ValueError, match='weights_init must be provided'):
            GaussianMixture(n_components=2, fix_weights=True)

    def test_fix_means_requires_init(self):
        with pytest.raises(ValueError, match='means_init must be provided'):
            GaussianMixture(n_components=2, fix_means=True)

    def test_n_parameters_by_covariance_type(self):
        _, gmm = self.make_fitted()
        gmm.n_components = 2

        gmm.covariance_type = 'full'
        assert gmm._n_parameters() == 6 + 4 + 1
        gmm.covariance_type = 'tied'
        assert gmm._n_parameters() == 3 + 4 + 1
        gmm.covariance_type = 'diag'
        assert gmm._n_parameters() == 4 + 4 + 1
        gmm.covariance_type = 'spherical'
        assert gmm._n_parameters() == 2 + 4 + 1

        gmm.covariance_type = 'full'
        gmm.fix_means = True
        assert gmm._n_parameters() == 6 + 0 + 1
        gmm.fix_means = False
        gmm.fix_weights = True
        assert gmm._n_parameters() == 6 + 4 + 0

        gmm.fix_weights = False
        gmm.covariance_type = 'wrong'
        with pytest.raises(ValueError, match='covariance_type must be'):
            gmm._n_parameters()

    def test_posterior_gmm_pulls_toward_observation(self):
        _, gmm = self.make_fitted()
        X_obs = np.array([[0.3, -0.2], [5.1, 4.9]])
        Sigma = np.array([np.eye(2) * 1e-4, np.eye(2) * 1e-4])
        A = np.eye(2)

        posts = gmm.posterior_GMM(X_obs, Sigma, A)
        assert len(posts) == 2
        # with tiny observation error, posterior means collapse onto X_obs
        for i in range(2):
            assert np.allclose(posts[i].means_, X_obs[i], atol=1e-2)

    def test_posterior_gmm_requires_full_covariance(self):
        rng = np.random.default_rng(1)
        gmm = GaussianMixture(n_components=2, covariance_type='diag')
        gmm.fit(rng.normal(size=(50, 2)))
        with pytest.raises(NotImplementedError, match='full covariance'):
            gmm.posterior_GMM(rng.normal(size=(3, 2)),
                              np.array([np.eye(2)] * 3), np.eye(2))

    def test_new_gmm(self):
        _, gmm = self.make_fitted()
        covs = np.array([np.eye(2), np.eye(2) * 2])
        means = np.array([[0.0, 0.0], [4.0, 4.0]])
        new = gmm.new_GMM(covs, means)
        assert np.allclose(new.means_, means)
        assert np.allclose(new.covariances_, covs)
        assert np.allclose(new.weights_, gmm.weights_)
        # the new GMM is a usable estimator
        assert new.score_samples(np.array([[0.0, 0.0]])).shape == (1, )


class TestGaussianMixture:

    def test_downward_compatibility(self):
        # should work as scikit-learn's GaussianMixture
        # if no new feature used
        X = np.random.normal(size=(100, 2))
        gmm = GaussianMixture(n_components=2,
                              covariance_type='full',
                              random_state=0)
        gmm_sk = SK_GaussianMixture(n_components=2,
                                    covariance_type='full',
                                    random_state=0)

        gmm.fit(X)
        gmm_sk.fit(X)

        assert np.allclose(gmm.means_, gmm_sk.means_)
        assert np.allclose(gmm.covariances_, gmm_sk.covariances_)
        assert np.allclose(gmm.weights_, gmm_sk.weights_)
        assert np.allclose(gmm.predict(X), gmm_sk.predict(X))
        assert np.allclose(gmm.score(X), gmm_sk.score(X))

    def test_fix_means(self):
        X = np.random.normal(size=(100, 2))
        gmm = GaussianMixture(n_components=2,
                              covariance_type='full',
                              random_state=0,
                              fix_means=True,
                              means_init=np.array([[0, 0], [1, 1]]))

        gmm.fit(X)
        assert np.allclose(gmm.means_, np.array([[0, 0], [1, 1]]))

    def test_fix_weights(self):
        X = np.random.normal(size=(100, 2))
        gmm = GaussianMixture(n_components=2,
                              covariance_type='full',
                              random_state=0,
                              fix_weights=True,
                              weights_init=np.array([0.6, 0.4]))

        gmm.fit(X)
        assert np.allclose(gmm.weights_, np.array([0.6, 0.4]))
