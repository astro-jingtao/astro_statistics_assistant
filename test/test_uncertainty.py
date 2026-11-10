import numpy as np
import pytest

import asa.uncertainty as unc


class TestSampleBasedPropagation:

    def test_args_propagation(self):
        np.random.seed(0)
        func = lambda x, y: x + y  # noqa: E731
        samples = unc.sample_based_propagation(func, [(5, 1), (3, 0.5)],
                                               args_pos=[0, 1],
                                               n_samples=20000)
        assert samples.shape == (20000, )
        assert np.isclose(samples.mean(), 8, atol=0.05)
        assert np.isclose(samples.std(), np.sqrt(1 + 0.25), atol=0.05)

    def test_args_scalar_and_array(self):
        np.random.seed(1)
        func = lambda x, c: x + c  # noqa: E731
        x = np.array([1.0, 2.0])
        x_err = np.array([0.1, 0.2])
        samples = unc.sample_based_propagation(func, [(x, x_err), 10],
                                               args_pos=[0],
                                               n_samples=1000)
        assert samples.shape == (1000, 2)
        assert np.allclose(samples.mean(axis=0), [11, 12], atol=0.05)

    def test_kwargs_propagation(self):
        np.random.seed(2)
        func = lambda x=0, y=0: x * y  # noqa: E731
        samples = unc.sample_based_propagation(func,
                                               [],
                                               kwargs={'x': (2, 0.1),
                                                       'y': (3, 0.1)},
                                               kwargs_key={'x': 0, 'y': 0},
                                               n_samples=5000)
        assert samples.shape == (5000, )
        assert np.isclose(samples.mean(), 6, atol=0.05)

    def test_ndim_mismatch_raises(self):
        func = lambda x: x  # noqa: E731
        with pytest.raises(ValueError, match='different for argument 0'):
            unc.sample_based_propagation(func, [(np.array([1.0, 2.0]), 0.1)],
                                         args_pos=[0])
        with pytest.raises(ValueError, match='keyword argument'):
            unc.sample_based_propagation(func, [],
                                         kwargs={'x': (np.array([1.0]), 0.1)},
                                         kwargs_key={'x': 0})


class TestOneElement:

    def test_log(self):  # sourcery skip: bin-op-identity

        assert unc.log(1, 2) == np.abs(2 / 1)
        assert unc.log(2, 2) == np.abs(2 / 2)
        assert unc.log(3, 2) == np.abs(2 / 3)

        assert unc.log(1, 2, with_value=True) == (np.abs(2 / 1), np.log(1))
        assert unc.log(2, 2, with_value=True)[0] == unc.log(2, 2)

    def test_log10(self):  # sourcery skip: bin-op-identity

        assert unc.log10(1, 2) == np.abs(2 / 1 / np.log(10))
        assert unc.log10(2, 2) == np.abs(2 / 2 / np.log(10))
        assert unc.log10(3, 2) == np.abs(2 / 3 / np.log(10))

        assert unc.log10(1, 2, with_value=True) == (np.abs(2 / 1 / np.log(10)),
                                                    np.log10(1))
        assert unc.log10(2, 2, with_value=True)[0] == unc.log10(2, 2)

    def test_log10_snr(self):  # sourcery skip: bin-op-identity
        assert unc.log10_snr(1, 2) == np.log10(1) / unc.log10(1, 2)
        assert unc.log10_snr(2, 2) == np.log10(2) / unc.log10(2, 2 / 2)
        assert unc.log10_snr(3, 2) == np.log10(3) / unc.log10(3, 3 / 2)

    def test_exp(self):

        assert unc.exp(1, 2) == np.abs(2 * np.exp(1))
        assert unc.exp(2, 2) == np.abs(2 * np.exp(2))
        assert unc.exp(3, 4) == np.abs(4 * np.exp(3))
        assert unc.exp(-3, 2) == np.abs(2 * np.exp(-3))

        assert unc.exp(1, 2,
                       with_value=True) == (np.abs(2 * np.exp(1)), np.exp(1))
        assert unc.exp(2, 2, with_value=True)[0] == unc.exp(2, 2)

    def test_power(self):  # sourcery skip: bin-op-identity

        assert unc.power(1, 2, a=1) == np.abs(1 * 1**(1 - 1) * 2)
        assert unc.power(1, 2, a=2) == np.abs(2 * 1**(2 - 1) * 2)
        assert unc.power(2, 2, a=2) == np.abs(2 * 2**(2 - 1) * 2)
        assert unc.power(-2, 2, a=2) == np.abs(2 * (-2)**(2 - 1) * 2)
        assert unc.power(3, 4, a=-2) == np.abs(-2 * 3**(-2 - 1) * 4)

        assert unc.power(1, 2, a=1,
                         with_value=True) == (np.abs(1 * 1**(1 - 1) * 2), 1)
        assert unc.power(1, 2, a=2, with_value=True)[0] == unc.power(1, 2, a=2)

    def test_power_snr(self):

        # sourcery skip: no-loop-in-tests
        for _ in range(10):
            x = np.random.uniform(1, 10)
            x_snr = np.random.uniform(0.1, 10)
            a = np.random.uniform(-10, 10)
            assert np.isclose(unc.power_snr(x, x_snr, a=a),
                              np.power(x, a) / unc.power(x, x / x_snr, a=a))
            # assert unc.power_snr(x, x_snr, a=a) == np.power(x, a) / unc.power(x, x/x_snr, a=a)

    def test_square(self):

        assert unc.square(1, 2) == np.abs(2 * 1**(2 - 1) * 2)
        assert unc.square(2, 2) == np.abs(2 * 2**(2 - 1) * 2)
        assert unc.square(3, 4) == np.abs(2 * 3**(2 - 1) * 4)
        assert unc.square(-2, 2) == np.abs(2 * (-2)**(2 - 1) * 2)

        assert unc.square(1, 2,
                          with_value=True) == (np.abs(2 * 1**(2 - 1) * 2), 1)
        assert unc.square(1, 2, with_value=True)[0] == unc.square(1, 2)

    def test_square_snr(self):

        # sourcery skip: no-loop-in-tests
        for _ in range(10):
            x = np.random.uniform(-10, 10)
            x_snr = np.random.uniform(0.1, 10)
            assert np.isclose(unc.square_snr(x, x_snr),
                              np.square(x) / unc.square(x, x / x_snr))


class TestTwoElement:

    def test_ratio(self):

        assert unc.ratio(1, 2, 0.1,
                         0.2) == np.abs(1 / 2) * np.sqrt((0.1 / 1)**2 +
                                                         (0.2 / 2)**2)
        assert unc.ratio(6, 3, 1,
                         1) == np.abs(6 / 3) * np.sqrt((1 / 6)**2 + (1 / 3)**2)

        assert unc.ratio(1, 2, 0.1, 0.2,
                         with_value=True) == (np.abs(1 / 2) *
                                              np.sqrt((0.1 / 1)**2 +
                                                      (0.2 / 2)**2), 1 / 2)
        assert unc.ratio(6, 3, 1, 1,
                         with_value=True)[0] == unc.ratio(6, 3, 1, 1)

    def test_multiply(self):

        assert unc.multiply(1, 1, 2, 2) == np.sqrt((1 * 2)**2 + (1 * 2)**2)
        assert unc.multiply(1, 2, 3, 4) == np.sqrt((1 * 4)**2 + (2 * 3)**2)

        assert unc.multiply(1, 1, 2, 2,
                            with_value=True) == (np.sqrt((1 * 2)**2 +
                                                         (1 * 2)**2), 1)
        assert unc.multiply(1, 2, 3, 4,
                            with_value=True)[0] == unc.multiply(1, 2, 3, 4)


class TestNElement:

    def test_sum(self):  # sourcery skip: bin-op-identity
        assert unc.sum([1, 2, 3], [1, 2, 3]) == np.sqrt(1**2 + 2**2 + 3**2)

        assert unc.sum([1, 2, 3], [1, 2, 3],
                       w=[1, 1,
                          1]) == np.sqrt((1 / 3)**2 + (2 / 3)**2 + (3 / 3)**2)
        assert unc.sum([1, 2, 3], [1, 2, 3],
                       w=[1, 1, 0]) == np.sqrt((1 / 2)**2 + (2 / 2)**2)
        assert unc.sum([1, 2, 3], [1, 2, 3],
                       w=[2, 2,
                          2]) == np.sqrt((1 / 3)**2 + (2 / 3)**2 + (3 / 3)**2)

        assert unc.sum([1, 2, 3], [1, 2, 3],
                       a=[1, 1, 1]) == np.sqrt(1**2 + 2**2 + 3**2)
        assert unc.sum([1, 2, 3], [1, 2, 3], a=[1, 1,
                                                0]) == np.sqrt(1**2 + 2**2)
        assert unc.sum([1, 2, 3], [1, 2, 3],
                       a=[2, 2,
                          2]) == np.sqrt((1 * 2)**2 + (2 * 2)**2 + (3 * 2)**2)

        assert unc.sum([1, 2, 3], [1, 2, 3],
                       with_value=True) == (np.sqrt(1**2 + 2**2 + 3**2), 6)
        assert unc.sum([1, 2, 3], [1, 2, 3],
                       with_value=True)[0] == unc.sum([1, 2, 3], [1, 2, 3])


# class TestSNR:

#     def test_log10(self):  # sourcery skip: bin-op-identity

#         assert unc.log10(1, 2) == np.abs(2 / 1 / np.log(10))
#         assert unc.log10(2, 2) == np.abs(2 / 2 / np.log(10))
#         assert unc.log10(3, 2) == np.abs(2 / 3 / np.log(10))

#     def test_power(self):

#         assert unc.exp(1, 2) == np.abs(2 * np.exp(1))
#         assert unc.exp(2, 2) == np.abs(2 * np.exp(2))
#         assert unc.exp(3, 4) == np.abs(4 * np.exp(3))
#         assert unc.exp(-3, 2) == np.abs(2 * np.exp(-3))


class TestPropagationSeeding:

    def test_random_state_reproducible(self):
        func = lambda x, y: x + y  # noqa: E731
        kwargs = {'args_pos': [0, 1], 'n_samples': 100, 'random_state': 0}
        s1 = unc.sample_based_propagation(func, [(5, 1), (3, 0.5)], **kwargs)
        s2 = unc.sample_based_propagation(func, [(5, 1), (3, 0.5)], **kwargs)
        np.testing.assert_array_equal(s1, s2)
